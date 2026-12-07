"""CUDA-graph compatibility adapter for the fixed single-scale control."""
import importlib.util
import hashlib
from pathlib import Path
import torch
import stage3_runner as runner

original_load=runner.base.load_model
original_id=runner.identity


def identity(args):
    if args.variant!="single_scale" or args.method!="r1":
        raise ValueError("This adapter serves only the Route 1 single-scale control")
    return hashlib.sha256(original_id(args).encode()+Path(__file__).read_bytes()).hexdigest()


def load(version,lookback,horizon,channels,variant):
    if variant!="single_scale":
        return original_load(version,lookback,horizon,channels,variant)
    model_path=version/"model.py"
    source=model_path.read_text(encoding="utf-8")
    before="weights = weights * 0 + weights.new_tensor([0, 1, 0])"
    after="weights = weights * 0 + self._stage3_single_scale_weights"
    if source.count(before)!=1:
        raise RuntimeError("Unexpected semantic source for single-scale control")
    spec=importlib.util.spec_from_file_location("stage3_single_scale_compat",model_path)
    module=importlib.util.module_from_spec(spec)
    exec(compile(source.replace(before,after),str(model_path),"exec"),module.__dict__)
    instance=module.Model(lookback,horizon,channels,variant=variant)
    instance.register_buffer("_stage3_single_scale_weights",torch.tensor([0.,1.,0.]),persistent=False)
    return instance


if __name__=="__main__":
    runner.base.load_model=load
    runner.identity=identity
    runner.main()
