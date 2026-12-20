# Code referenced from https://gist.github.com/gyglim/1f8dfb1b5c82627ae3efcfbbadb9f514
# Rewritten to use torch's SummaryWriter instead of tensorflow.

import numpy as np
from torch.utils.tensorboard import SummaryWriter


class Logger(object):

    def __init__(self, log_dir):
        """Create a summary writer logging to log_dir."""
        self.writer = SummaryWriter(log_dir)

    def scalar_summary(self, tag, value, step):
        """Log a scalar variable."""
        self.writer.add_scalar(tag, float(value), step)
        self.writer.flush()

    def image_summary(self, tag, images, step):
        """Log a list of images (HxWx3 uint8)."""
        for i, img in enumerate(images):
            self.writer.add_image('%s/%d' % (tag, i), img, step, dataformats='HWC')
        self.writer.flush()

    def histo_summary(self, tag, values, step, bins=1000):
        """Log a histogram of the tensor of values."""
        self.writer.add_histogram(tag, np.asarray(values), step, bins=bins)
        self.writer.flush()
