import cv2
import numpy as np
from PIL import Image
import os

def compare_images(image1, image2):
    # Convert images to grayscale
  
    
    image1_array = np.array(image1)
    image2_array = np.array(image2)

    
    
    # Initialize counters for the same pixels and total second image pixels
    count_same_pixel = 0
    total_second_pixel = 0
    total_first_pixel = 0
    
  
    
   

    # Iterate through each row
    for row in range(image1.height):
        for col in range(image1.width):
            pixel1 = image1_array[row, col]
            pixel2 = image2_array[row, col]
            
        
        # Ignore black areas in the second image list(pixel2) in color_pixel
            if pixel2 > 0:
               #if list(pixel2) in color_pixel:
                  total_first_pixel += 1
                  total_second_pixel += 1
                  if pixel1 ==  pixel2:
                     count_same_pixel += 1

    # Calculate the percentage of same pixels
    percentage_same_pixel = (count_same_pixel / total_second_pixel) * 100

    return percentage_same_pixel
    
    
'''
# Ensure both images have the same dimensions
    if image1_array.shape != image2_array.shape:
       raise ValueError("Both images must have the same dimensions")

# Create a mask to exclude black pixels in the second image
    mask = image2_array != 0

# Calculate the number of matching pixels excluding black pixels in the second image
    matching_pixels = np.sum((image1_array == image2_array) & mask)

# Calculate the total number of non-black pixels in the second image
    total_non_black_pixels = np.sum(mask)

# Calculate the percentage of matching pixels
    if total_non_black_pixels > 0:
       percentage_matching = (matching_pixels / total_non_black_pixels) * 100
    else:
       percentage_matching = 0  # Handle the case where there are no non-black pixels

    print(f'Percentage of matching pixels (excluding black pixels): {percentage_matching:.2f}%')
    return percentage_matching

#print(f"Percentage of the same pixels (excluding black areas in the second image)
'''
# Load images
'''
image1 = cv2.imread('/home/swz45/Documents/awesome-semantic-segmentation-pytorch/awesome-semantic-segmentation-pytorch-master/runs/pred_pic_Lamine/fcn32s_vgg16_substrate/4_raw.png')
image2 = cv2.imread('/home/swz45/Documents/awesome-semantic-segmentation-pytorch/awesome-semantic-segmentation-pytorch-master/runs/pred_pic_Lamine/fcn32s_vgg16_substrate/4_gt_msk.png')
'''

avg_percentage_of_match = 0

for item in os.listdir('/home/swz45/Documents/awesome-semantic-segmentation-pytorch/awesome-semantic-segmentation-pytorch-master/runs/pred_pic_Lamine/psp_resnet50_substrate'):
    
    if '_raw.png' in item:
       image1 = Image.open('/home/swz45/Documents/awesome-semantic-segmentation-pytorch/awesome-semantic-segmentation-pytorch-master/runs/pred_pic_Lamine/psp_resnet50_substrate/' + item)
       item2 = item.split('_')[0] + '_gt_msk.png'
       
       image2 = Image.open('/home/swz45/Documents/awesome-semantic-segmentation-pytorch/awesome-semantic-segmentation-pytorch-master/runs/pred_pic_Lamine/psp_resnet50_substrate/' + item2)
       
       print(item)
       print(item2)
    
       match_percentage = compare_images(image1, image2)
    
       print(match_percentage)
    
       avg_percentage_of_match += match_percentage
    
    #print(match_percentage)

avg_percentage_of_match = avg_percentage_of_match/48 

print('average accuracy of all label in test dataset: ', avg_percentage_of_match)
#image1 = cv2.imread('/home/swz45/Documents/ss_port/colofulmaskchunk/Lamine_101623_EGN_noshadow_3cm_rect_wcr_ss_port_00004_colormask.jpg')
#image2 = cv2.imread('/home/swz45/Documents/ss_port/colofulmaskchunk/Lamine_101623_EGN_noshadow_3cm_rect_wcr_ss_port_00004_colormask.jpg')

# Compare images and print the match percentage
#match_percentage = compare_images(image1, image2)
#print(match_percentage)

