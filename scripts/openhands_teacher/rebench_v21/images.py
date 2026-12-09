"""Verify an immutable native image and materialize it for unprivileged, project-local sandboxes."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from task import ROOT, RUNTIME, read, save, within

BASE = RUNTIME / "swe_rebench_v21"
OCI = "application/vnd.oci.image."
HASH = re.compile(r"sha256:[0-9a-f]{64}\Z")


def image_ref(value):
    if not isinstance(value, str) or value.count("@") != 1:
        raise ValueError("V2.1 requires image_name pinned by SHA-256")
    name, stamp = value.split("@")
    if not HASH.fullmatch(stamp) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]+", name):
        raise ValueError("Invalid pinned image reference")
    registry_repo, slash, leaf = name.rpartition("/")
    if not slash or not leaf or ".." in name.split("/"):
        raise ValueError("Expected a registry/repository image name")
    return registry_repo + "/" + leaf.split(":")[0] + "@" + stamp, stamp


def tool(name):
    local = BASE / "tools/usr/bin" / name
    found = str(local) if local.is_file() else shutil.which(name)
    if not found:
        raise RuntimeError(f"Missing {name}. Use the project-local installation described in the V2.1 README.")
    return found


def sha_file(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def local_env(temp):
    home = BASE / "tool-home"
    home.mkdir(parents=True, exist_ok=True)
    return {**os.environ, "HOME": str(home), "TMPDIR": str(temp), "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_DATA_HOME": str(home / "data"), "XDG_CACHE_HOME": str(home / "cache"),
            "XDG_RUNTIME_DIR": str(temp), "DOCKER_CONFIG": str(home / "docker")}


def blob(layout, stamp, size=None):
    if not HASH.fullmatch(stamp):
        raise ValueError("Malformed OCI blob digest")
    path = within(layout, "blobs/sha256/" + stamp[7:])
    if not path.is_file() or (size is not None and path.stat().st_size != size) or sha_file(path) != stamp:
        raise ValueError("Missing or corrupted OCI blob " + stamp)
    return path


def copy_layout_source(ref, layout, temp):
    policy = temp / "policy.json"
    # Integrity is anchored in the digest from the pinned dataset row; registry TLS remains enabled.
    save(policy, {"default": [{"type": "insecureAcceptAnything"}]})
    subprocess.run([tool("skopeo"), "--policy", str(policy), "copy", "--all", "--preserve-digests",
                    "docker://" + ref, "oci:" + str(layout) + ":instance"], check=True, env=local_env(temp))


def write_blob(dest, obj, media):
    data = json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode()
    hx = hashlib.sha256(data).hexdigest()
    (dest / hx).write_bytes(data)
    return {"mediaType": media, "size": len(data), "digest": "sha256:" + hx}


def hardlink(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def materialize(image, offline_layout=None, *, cache_dir=None):
    import fcntl
    ref, pinned = image_ref(image)
    # Evaluation workers may unpack into their own disposable cache under .runtime.
    images = BASE / "images" if cache_dir is None else within(RUNTIME, cache_dir)
    images.mkdir(parents=True, exist_ok=True)
    destination = images / pinned[7:]
    with (images / (pinned[7:] + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = destination / "image.json"
        if receipt.is_file():
            info = read(receipt)
            if info["pinned_digest"] != pinned or not (destination / "rootfs").is_dir():
                raise ValueError("Invalid cached image receipt")
            return info
        with tempfile.TemporaryDirectory(dir=images, prefix=".stage-") as td:
            tmp = Path(td)
            if offline_layout is None:
                layout = tmp / "registry"
                copy_layout_source(ref, layout, tmp)
            else:
                layout = within(ROOT, offline_layout)
            if read(within(layout, "oci-layout")).get("imageLayoutVersion") != "1.0.0":
                raise ValueError("Expected an OCI image layout")
            indexfile = within(layout, "index.json")
            root = indexfile if sha_file(indexfile) == pinned else blob(layout, pinned)
            man, selected = read(root), pinned
            while "manifests" in man:
                matches = [d for d in man["manifests"] if d.get("platform", {}).get("os") == "linux"
                           and d["platform"].get("architecture") == "amd64"]
                if not matches:
                    raise ValueError("Image has no Linux/amd64 manifest")
                child = matches[0]
                selected = child["digest"]
                man = read(blob(layout, selected, child["size"]))
            if man.get("schemaVersion") != 2 or not man.get("layers"):
                raise ValueError("Expected a v2 image manifest with layers")
            clean = tmp / "native"
            blobs = clean / "blobs/sha256"
            blobs.mkdir(parents=True)
            desc = man["config"]
            source = blob(layout, desc["digest"], desc["size"])
            config = read(source)
            if (config.get("os"), config.get("architecture")) != ("linux", "amd64"):
                raise ValueError("Image config platform is not Linux/amd64")
            hardlink(source, blobs / desc["digest"][7:])
            diffids = config["rootfs"]["diff_ids"]
            if len(diffids) != len(man["layers"]):
                raise ValueError("Number of config diff IDs does not match the manifest")
            layers = []
            for layer, diffid in zip(man["layers"], diffids):
                src = blob(layout, layer["digest"], layer["size"])
                media = layer["mediaType"]
                if media.endswith("+zstd"):
                    if not HASH.fullmatch(diffid):
                        raise ValueError("Malformed layer diff ID")
                    expanded = blobs / diffid[7:]
                    with expanded.open("wb") as out:
                        subprocess.run(["zstd", "-dc", str(src)], check=True, stdout=out)
                    if sha_file(expanded) != diffid:
                        raise ValueError("Uncompressed zstd diff ID mismatch")
                    layers.append({"digest": diffid, "size": expanded.stat().st_size, "mediaType": OCI + "layer.v1.tar"})
                else:
                    media_map = {OCI+"layer.v1.tar": OCI+"layer.v1.tar", OCI+"layer.v1.tar+gzip": OCI+"layer.v1.tar+gzip",
                                 "application/vnd.docker.image.rootfs.diff.tar.gzip": OCI+"layer.v1.tar+gzip",
                                 "application/vnd.docker.image.rootfs.diff.tar": OCI+"layer.v1.tar"}
                    if media not in media_map:
                        raise ValueError("Unsupported image layer media type " + media)
                    hardlink(src, blobs / layer["digest"][7:])
                    layers.append({"digest": layer["digest"], "size": layer["size"], "mediaType": media_map[media]})
            native = {"schemaVersion": 2, "mediaType": OCI+"manifest.v1+json", "layers": layers,
                      "config": {**desc, "mediaType": OCI+"config.v1+json"}}
            tag = write_blob(blobs, native, OCI+"manifest.v1+json")
            tag["annotations"] = {"org.opencontainers.image.ref.name": "instance"}
            save(clean/"oci-layout", {"imageLayoutVersion": "1.0.0"})
            save(clean/"index.json", {"schemaVersion": 2, "manifests": [tag]})
            # Both umoci entry points apply the same OCI layers. Disposable double-control jobs
            # need only the rootfs and can omit the runtime bundle's repack/mtree inventory.
            raw_only = os.environ.get("TRAJFIX_OCI_ROOTFS_ONLY") == "1"
            package = tmp / ("unpacked" if raw_only else "bundle")
            native_args = (["raw"] if raw_only else []) + ["unpack", "--rootless", "--image",
                                                          str(clean)+":instance", str(package)]
            subprocess.run(["bwrap", "--ro-bind", "/", "/", "--bind", str(tmp), str(tmp), "--unshare-all",
                            "--dev", "/dev", "--proc", "/proc", "--", tool("umoci"), *native_args],
                           check=True, env=local_env(tmp))
            final = tmp/"publish"
            final.mkdir()
            (package if raw_only else package/"rootfs").rename(final/"rootfs")
            settings = config.get("config") or {}
            info = {"pinned_digest": pinned, "selected_digest": selected, "config_digest": desc["digest"],
                    "rootfs": str((destination/"rootfs").relative_to(ROOT)), "image_env": settings.get("Env") or [],
                    "image_user": settings.get("User") or "", "entrypoint": settings.get("Entrypoint") or [],
                    "image_workdir": settings.get("WorkingDir") or "/", "platform": "linux/amd64"}
            save(final/"image.json", info)
            final.rename(destination)
    return info
