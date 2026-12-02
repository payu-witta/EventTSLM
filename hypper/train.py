import argparse

import torch

from hypper.model import train
from hypper.runtime import add_args, setup

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train HYPPER.")
    add_args(p)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--output-path", default="outputs/model_output", help="Directory for checkpoints and logs.")
    p.add_argument("--moment-init", help="Checkpoint whose MOMENT weights start the run.")
    args = p.parse_args()

    data, model = setup(args)
    if args.moment_init:
        state = torch.load(args.moment_init, map_location=model.device)
        model.moment_model.load_state_dict(state.get("moment_state_dict", state))
    train(model, data.train_loader, data.test_loader, data.vali_loader, args.epochs, args.output_path)
