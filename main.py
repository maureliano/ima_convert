import os
import cv2
import numpy as np
import sys
from KEII_IR_Sdk.KEII_Sdk import KEII_Sdk

def fliter_Temperature(Temperature_img):
    h,w = Temperature_img.shape[0],Temperature_img.shape[1]
    Temperature_img1 = Temperature_img.flatten()
    idxs1 = np.where( Temperature_img1<-40)[0]
    idxs2 = np.where( np.isinf(Temperature_img1))[0]
    idxs = np.concatenate((idxs1, idxs2))
    for idx in idxs:
        # 确保索引不会越界  
        start = int(max(0, idx - 4)  )
        end = int(min(Temperature_img1.size, idx + 4)  )
        corrding = Temperature_img1[start:end]  
        # 过滤掉低于-40度或无穷大的值  
        corrding = corrding[(corrding > -40) & (~np.isinf(corrding))] 
        if len(corrding) ==0 :
            start = int(max(0, idx - 10) ) 
            end = int(min(Temperature_img1.size, idx + 10)  )
            corrding = Temperature_img[idx-10:idx+10]
        corrding_avg = np.mean(corrding)
        Temperature_img1[idx] = corrding_avg
    Temperature_img1 = Temperature_img1.reshape(h, w) 
    return Temperature_img1


if __name__ == '__main__': #独立运行时测
    #--------------------------------------  
    #    工作目录
    #--------------------------------------
    workdir = os.path.dirname(__file__)
    #---------------------------------------#
    #    数据处理sdk初始化
    #---------------------------------------#  
    if sys.platform.startswith('linux'):
        keii_sdk_path = 'KEII_IR_Sdk/lib/linux/x64/libKYCore.so'            #linux
        keii_sdk_path = os.path.abspath(os.path.join(workdir, keii_sdk_path) )
        keii_sdk = KEII_Sdk(keii_sdk_path)
        imagepath = r"220kV荆鹅2X46线#003塔_A相复合绝缘子.JPG"
        ky_temp = keii_sdk.read_keii_jpg(imagepath)
        ky_temp = fliter_Temperature(ky_temp)
        img = cv2.normalize(ky_temp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imshow("img",img)
        cv2.waitKey(0)
        
        

        
        

    
