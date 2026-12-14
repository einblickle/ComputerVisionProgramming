import cv2 
import numpy as np
from skimage.morphology import skeletonize
from skimage import data
from skimage.util import invert
import skimage
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D



plt.close('all')
# load image


img_legos = cv2.imread(r'./images/legos.jpg', cv2.IMREAD_COLOR)
img_legos = cv2.cvtColor(img_legos, cv2.COLOR_BGR2RGB)

img_detail = img_legos[0:240, 160:400, :]





img_green = img_legos[ :, :, 1]
img_inv_blue = 255-img_legos[ :, :, 2]
img_red = img_legos[ :, :, 0]



fig = plt.figure()
plt.imshow(img_legos, cmap='gray')
plt.tick_params(axis='both', labelsize=25)
plt.show()

fig = plt.figure()
plt.imshow(img_detail, cmap='gray')
plt.axis('off')
plt.show()


fig = plt.figure()
plt.imshow(img_green, cmap='gray')
plt.axis('off')
plt.show()

fig = plt.figure()
plt.imshow(img_inv_blue, cmap='gray')
plt.axis('off')
plt.show()

fig = plt.figure()
plt.imshow(img_red, cmap='gray')
plt.axis('off')
plt.show()

