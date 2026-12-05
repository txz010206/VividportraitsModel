"""This script contains the test options for Deep3DFaceRecon_pytorch
"""
import os
from .base_options import BaseOptions
script_dir = os.path.dirname(os.path.abspath(__file__))
bfm_pre = os.path.dirname(script_dir)


class TestOptions(BaseOptions):
    """This class includes test options.

    It also includes shared options defined in BaseOptions.
    """

    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)  # define shared options
        parser.add_argument('--phase', type=str, default='test', help='train, val, test, etc')
        parser.add_argument('--dataset_mode', type=str, default=None, help='chooses how datasets are loaded. [None | flist]')
        parser.add_argument('--img_folder', type=str, default=os.path.join(bfm_pre, 'datasets/examples'), help='folder for test images.')

        # Dropout and Batchnorm has different behavior during training and test.
        self.isTrain = False
        return parser
