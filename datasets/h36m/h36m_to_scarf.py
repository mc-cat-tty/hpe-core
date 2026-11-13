"""
Copyright (C) 2021 Event-driven Perception for Robotics

Author: @mc-cat-tty

E.g.: python -m datasets.h36m.h36m_to_scarf --input_folder <EH36M-FOLDER> --output_folder <EH36M-FOLDER> --write_images --write_annotation --from_scratch --ts_scaler 1 --inspect_every 200
"""

import argparse
from argparse import Namespace
from .h36m_to_surf import run_conversion
from datasets.utils.events_representation import ScarfSurface

def get_argparser():
    p = argparse.ArgumentParser(description='Convert the YARP H3.6M events and ground truth to SCARF frames '
                                            'and MoveNet annotations.',
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--frame_width', default=640, type=int)
    p.add_argument('--frame_height', default=480, type=int)
    p.add_argument('--rf_size', default=14, type=int, help="Receptive field size; square shape")
    p.add_argument('--alpha', default=1.0, type=float, help="Events accumulation factor")
    p.add_argument('--C', default=0.3, type=float, help="Intensity")
    return p

class ScarfSurfaceCLI(ScarfSurface):
    @staticmethod
    def surf_params_adaptr(args: Namespace) -> dict:
        return {
            "img_res": (args.frame_width, args.frame_height),
            "rf_size": args.rf_size,
            "alpha": args.alpha,
            "C": args.C
        }


def main():
    p = get_argparser()
    run_conversion(ScarfSurfaceCLI, p)


if __name__ == '__main__':
    main()
