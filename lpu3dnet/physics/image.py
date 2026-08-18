"""Image helpers shared by tokenization and inference.

`Image_process.clean_img` turns the VQ-VAE decoder output (a float tensor) into a
binary pore/grain volume with a two-class Otsu threshold. This is the segmentation
convention used everywhere in the pipeline; a fixed 0.5 threshold gives different
porosities and must not be substituted.
"""
import numpy as np
import porespy as ps
from skimage.filters import threshold_multiotsu
from skimage.measure import euler_number


class Image_process:

    def __init__(self, im=None):
        self.im = im

    @staticmethod
    def phi(im_input):
        """Porosity (fraction of True/1 voxels)."""
        return ps.metrics.porosity(im_input)

    @staticmethod
    def eul(im, conn=3):
        """Euler number of the pore phase (scikit-image, 26-connectivity by default)."""
        return euler_number(im, connectivity=conn)

    @staticmethod
    def clean_img(tensor_img):
        """Segment a batch of decoder outputs (b, 1, x, y, z) with two-class Otsu.

        Returns an int array of shape (b, x, y, z) with 1 = pore, 0 = grain.
        """
        f_images = tensor_img.detach().cpu().numpy()
        img_filt = []
        for i in range(f_images.shape[0]):
            img_t = f_images[i][0]
            thresholds = threshold_multiotsu(img_t, classes=2)
            img_filt.append(np.digitize(img_t, bins=thresholds))
        return np.array(img_filt)
