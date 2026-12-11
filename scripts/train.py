from scripts.training.wnac import *
from scripts.training.wnac import train

if __name__ == "__main__":
    import argbind
    from scripts.training.wnac import Accelerator
    args = argbind.parse_args()
    args = normalize_config_keys(args)
    args["args.debug"] = True
    with argbind.scope(args):
        with Accelerator() as accel:
            train(args, accel)
