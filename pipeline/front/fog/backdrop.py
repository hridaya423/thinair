from pathlib import Path
import cv2
import numpy as np

cache = Path('.cache/front/fog')
ride = cv2.imread(str(cache/'behind_0.jpg'))
sky = cv2.resize(ride, (320, 180), interpolation=cv2.INTER_AREA)
if sky.std() < 15:
    raise ValueError('Expected a game capture')
sky = cv2.GaussianBlur(sky, (0, 0), 5)
shade = np.linspace(1.12, .24, 180)[:, None, None]
cold = sky * shade * [.95, .8, .65] + [26, 12, 6]
cv2.imwrite(str(cache/'distant.png'), np.clip(cold, 0, 255).astype('uint8'))
