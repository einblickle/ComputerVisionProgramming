import cv2 
import numpy as np
from skimage.morphology import skeletonize
from skimage import data
from skimage.util import invert
import skimage
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D



def calcHuMoments(labels):
    """Calculate logarithmically scaled Hu moments for each labeled region.

    Args:
        labels (numpy.ndarray): Integer label image where each object uses a
            distinct positive label, starting at 1.

    Returns:
        numpy.ndarray: Array of shape (number_of_objects, 7). Each row contains
            the seven signed, logarithmically scaled Hu moments of one region.
    """
    numberOfObjects = np.max(labels)
    
    huMomentsList = []
    
    for region in np.arange(1, numberOfObjects+1):
        # isolate image
        img_tmp = np.zeros(labels.shape, dtype='uint8')
        
        img_tmp[labels == region] = 1
        
        # calculate hu Moment
        moment_central = skimage.measure.moments_central(img_tmp)
        moment_normal = skimage.measure.moments_normalized(moment_central)
        moment_Hu = skimage.measure.moments_hu(moment_normal)
        moment_Hu_log = -np.sign(moment_Hu) * np.log10(np.abs(moment_Hu) + 1e-30)
        huMomentsList.append(list(moment_Hu_log))
        pass
    
    huMoments = np.array(huMomentsList)
    return huMoments


def compareMomentWithReference(objectMoments, reference):
    """Find the reference region whose Hu moments are closest to the object.

    Args:
        objectMoments (numpy.ndarray): Hu moments of the object to locate.
        reference (numpy.ndarray): Hu moments of the labeled reference regions.

    Returns:
        int: One-based label number of the closest matching reference region.
    """
    diff = reference - objectMoments
    distance = np.linalg.norm(diff, axis =1)
    np.sum(np.abs(diff), axis=1)
    objectNumber = np.argmin(distance)+1
    
    return objectNumber



plt.close('all')
img = 255 - cv2.imread(r'C:\workspace\ComputerVision\Source\017_Kapitel_RegionenInBinaerbildern\Figs\motivation.png', cv2.IMREAD_ANYDEPTH)
labels = skimage.measure.label(img).astype('uint8')

huMoments = calcHuMoments(labels)


# analyze Object
obj = cv2.imread(r'.\images\Zange_binary.png', cv2.IMREAD_ANYDEPTH)
obj = obj/255
obj = obj.astype('uint8')

objMoments = calcHuMoments(obj)

objectNumber = compareMomentWithReference(objMoments, huMoments)


## Bild freistellen
obj_detected = np.zeros(labels.shape)
obj_detected[labels == objectNumber] = 255

plt.figure()
plt.imshow(obj)
plt.title("Object")
plt.show()

plt.figure()
plt.imshow(obj_detected)
plt.show()