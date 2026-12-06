from common500 import STUDY,casepath
def trialpath(n,arm,trial):
    casepath(n)
    assert arm in ('A','B','C') and 1<=int(trial)<=4
    return STUDY/'native_eval'/n/arm/f'r{int(trial):02d}'
