from config import Params
from dataclasses import dataclass, asdict
from random import randint, sample

@dataclass
class Experiment:
    run_id: int
    params: Params

def generate_params_list(n_test):
    params_list = []
    for i in range(n_test):
        m = randint(4.0, 10.0)
        k = randint(0.0, 10.0)
        c = randint(1.0, 4.0)
        exp = Experiment(i, Params(n=2, m=m, k=k, c=c))
        params_list.append(exp)
    return params_list

def param_sampler():
    params_list = generate_params_list(30)
    sampled = sample(params_list, k=1)
    return asdict(sampled[0])

if __name__=="__main__":
    exps = generate_params_list(20)
    #print(exps)
    #print(f"samples: {sample(exps, k=1)}")
    #print(asdict(param_sampler().params))
    print(param_sampler()["params"])