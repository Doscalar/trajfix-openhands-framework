"""Private before/after Git-tree attribution for TrajFix's one-file, one-function correction."""
from collections import defaultdict
from pathlib import PurePosixPath
import os

from tree_sitter_language_pack import get_parser

RULE = "one-file-one-function-v1"
LANG = {".rs":"rust", ".py":"python", ".go":"go", ".java":"java", ".js":"javascript",
        ".jsx":"javascript", ".mjs":"javascript", ".cjs":"javascript", ".ts":"typescript",
        ".tsx":"tsx", ".php":"php", ".rb":"ruby", ".c":"c", ".h":"c", ".cc":"cpp",
        ".cpp":"cpp", ".cxx":"cpp", ".hpp":"cpp", ".hh":"cpp", ".hxx":"cpp"}
CALLABLE = {"function_item","function_signature_item","function_definition","function_declaration",
            "method_declaration","method_definition","method_signature","method","singleton_method",
            "constructor_declaration","compact_constructor_declaration","generator_function_declaration",
            "generator_function","function_expression","arrow_function"}
CONTAINERS = {"mod_item","trait_item","class_definition","class_declaration","class_specifier",
              "struct_specifier","namespace_definition","namespace_declaration","module","class",
              "interface_declaration","enum_declaration","abstract_class_declaration"}
WS=b" \t\r\n"


def compact(node):
    return " ".join(node.text.decode("utf8","replace").split()) if node else ""


def function_name(node):
    name=node.child_by_field_name("name")
    if name:return compact(name)
    item=node.child_by_field_name("declarator")
    while item is not None:
        if item.type in {"identifier","field_identifier","qualified_identifier","operator_name","destructor_name"}:
            return compact(item)
        item=item.child_by_field_name("declarator")
    p=node.parent
    if p and p.type in ("variable_declarator","pair","assignment_expression","field_definition","public_field_definition"):
        return compact(p.child_by_field_name("name") or p.child_by_field_name("key")
                       or p.child_by_field_name("left") or p.child_by_field_name("property"))
    return ""


def block(body,node):
    start,end=node.start_byte,node.end_byte
    if node.parent and node.parent.type=="decorated_definition":
        start,end=node.parent.start_byte,node.parent.end_byte
    else:
        attr=node.prev_named_sibling
        while attr and (attr.type=="attribute_item" or
                        (attr.type in ("line_comment","block_comment") and attr.text.startswith((b"///",b"/**")))):
            if body[attr.end_byte:start].strip():break
            start=attr.start_byte;attr=attr.prev_named_sibling
    line=body.rfind(b"\n",0,start)+1
    if not body[line:start].strip():start=line
    line_end=body.find(b"\n",end)
    if line_end==-1:line_end=len(body)
    if not body[end:line_end].strip():end=min(len(body),line_end+1)
    return start,end


def declarations(body,language):
    if not body:return {}
    root=get_parser(language).parse(body).root_node
    if root.has_error:raise ValueError("incomplete_parse")
    by_name=defaultdict(list)
    def visit(node,owners,immediate):
        if node.type=="impl_item":
            trait=compact(node.child_by_field_name("trait"));typ=compact(node.child_by_field_name("type"))
            owners=owners+((f"<{typ} as {trait}>" if trait else typ),)
        elif node.type in CONTAINERS:
            name=compact(node.child_by_field_name("name"))
            if name:owners=owners+(name,)
        if node.type in CALLABLE:
            name=function_name(node)
            if name:
                receiver=node.child_by_field_name("receiver")
                if receiver:
                    types=[compact(p.child_by_field_name("type")) for p in receiver.named_children]
                    owners=owners+("".join(types) or compact(receiver),)
                owners=owners+(name,)
                start,end=block(body,node);children=[]
                for child in node.named_children:visit(child,owners,children)
                pos=start;chunks=[]
                for lo,hi in sorted(children):
                    chunks.append(body[pos:lo]);pos=hi
                chunks.append(body[pos:end])
                by_name["::".join(owners)].append((start,end,b"".join(chunks).strip(WS)))
                immediate.append((start,end))
                return
        for child in node.named_children:visit(child,owners,immediate)
    visit(root,(),[])
    return by_name


def only_definition_delta(old,new,before,after):
    if before and after:
        return old[:before[0]]==new[:after[0]] and old[before[1]:]==new[after[1]:]
    # Adding/deleting a declaration can also introduce/remove the adjacent blank line.
    body,other,span=(old,new,before) if before else (new,old,after)
    left=body[:span[0]].rstrip(WS);right=body[span[1]:].lstrip(WS)
    stop=len(other)-len(right)
    return (stop>=len(left) and other.startswith(left) and other.endswith(right)
            and not other[len(left):stop].strip(WS))


def classify_file(path,old,new):
    language=LANG.get(PurePosixPath(path).suffix.lower())
    entry={"path":path,"language":language,"functions":[]}
    if not language:return {**entry,"reason":"unsupported_file"}
    if b"\0" in old or b"\0" in new:return {**entry,"reason":"binary_file"}
    try:left,right=declarations(old,language),declarations(new,language)
    except (ValueError,LookupError,RecursionError) as e:return {**entry,"reason":str(e) or "unclassified_syntax"}
    spans=[]
    for name in sorted(left.keys()|right.keys()):
        # Exact siblings cancel first, so overloads and offset shifts do not inflate the count.
        new_defs=list(right.get(name,()));remaining=[]
        for a in left.get(name,()):
            j=next((i for i,b in enumerate(new_defs) if a[2]==b[2]),None)
            if j is None:remaining.append(a)
            else:new_defs.pop(j)
        for i in range(max(len(remaining),len(new_defs))):
            a=remaining[i] if i<len(remaining) else None
            b=new_defs[i] if i<len(new_defs) else None
            op="modified" if a and b else ("removed" if a else "added")
            record={"name":name,"change":op}
            if a:record["before_line"]=old.count(b"\n",0,a[0])+1
            if b:record["after_line"]=new.count(b"\n",0,b[0])+1
            entry["functions"].append(record);spans.append((a,b))
    if len(spans)>1:return {**entry,"reason":"multiple_functions"}
    if len(spans)!=1 or not only_definition_delta(old,new,*spans[0]):
        return {**entry,"reason":"changes_outside_one_function"}
    return entry


def recover_tree(git,base,snapshot):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        env={**os.environ,"GIT_INDEX_FILE":tmp+"/index"}
        git("read-tree",base,env=env)
        if snapshot["patch"]:
            git("apply","--cached","--binary","--whitespace=nowarn","-",env=env,
                data=snapshot["patch"].encode("utf8","surrogateescape"))
        tree=git("write-tree",env=env).stdout.decode().strip()
        if tree!=snapshot["tree"]:raise ValueError("Scope snapshot does not reproduce its actor tree")
        return tree


def inspect_trees(git,base,request):
    before,after=(recover_tree(git,base,request[key]) for key in ("before","after"))
    raw=git("diff","--raw","-z","--no-renames","--no-abbrev",before,after).stdout.split(b"\0")
    files=[]
    for header,path in zip(raw[0::2],raw[1::2]):
        m1,m2,oid1,oid2,status=header.decode("ascii").lstrip(":").split()
        name=os.fsdecode(path)
        if ({m1,m2}-{"000000","100644","100755"}) or (m1!="000000" and m2!="000000" and m1!=m2):
            files.append({"path":name,"functions":[],"reason":"nonregular_or_mode_change"});continue
        def blob(oid):return b"" if not oid.strip("0") else git("cat-file","blob",oid).stdout
        files.append(classify_file(name,blob(oid1),blob(oid2)))
    reason=("multiple_files" if len(files)>1 else next((f["reason"] for f in files if "reason" in f),None))
    patch=git("diff","--no-ext-diff","--no-textconv","--no-renames","--binary",before,after).stdout
    return {"rule":RULE,"ok":reason is None,"reason":reason,"before_tree":before,"after_tree":after,
            "files":files,"file_count":len(files),"function_count":sum(len(f["functions"]) for f in files),
            "step_patch":patch.decode("utf8","surrogateescape")}
