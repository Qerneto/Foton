import os
import numpy as np
import tensorflow as tf
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.optimizers import Adam
from unet import UNet
from skimage import io
import matplotlib.pyplot as plt
import tkinter
from tkinter import filedialog
import haralic


def cropping_data_set(input_image_set, input_mask_set):
    shift = tile_size
    out_img_set = []
    out_mask_set = []
    for image_number in range(len(input_image_set)):
        cur_img = input_image_set[image_number]
        cur_mask = input_mask_set[image_number]
        h, w, dim = cur_img.shape
        ybreak = False
        ypos = 0
        while not ybreak:
            if ypos + tile_size > h:
                ypos = h - tile_size
                ybreak = True
            xbreak = False
            xpos = 0
            while not xbreak:
                if xpos + tile_size > w:
                    xpos = w - tile_size
                    xbreak = True
                crop_img = cur_img[ypos:ypos + tile_size, xpos:xpos + tile_size]
                crop_mask = cur_mask[ypos:ypos + tile_size, xpos:xpos + tile_size]
                out_img_set.append(crop_img)
                out_mask_set.append(crop_mask)
                xpos += shift
            ypos += shift
    return out_img_set, out_mask_set

def weighted_binary_crossentropy(weight_black=1.3, weight_white=1.0):
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)

        # Вес выбирается по активному каналу
        weights = y_true[..., 0] * weight_black + y_true[..., 1] * weight_white

        bce = - (y_true * tf.math.log(y_pred) +
                 (1 - y_true) * tf.math.log(1 - y_pred))

        weighted_bce = weights[..., None] * bce

        return tf.reduce_mean(weighted_bce)

    return loss
def norm_mask(mask):
    _rows, _cols = mask.shape
    out_mask = np.zeros((_rows, _cols, class_count))
    out_mask[:, :, 0] = (mask == 0).astype(int)
    out_mask[:, :, 1] = (mask == 255).astype(int)
    return out_mask

def augmented_image_mask(image,mask):
    #rotate 90, 180, 270 degrees
    k = np.random.randint(0,4)
    image = np.rot90(image,k)
    mask = np.rot90(mask,k)

    #reflect horisontal
    if np.random.rand() > 0.5:
        image = np.fliplr(image)
        mask = np.fliplr(mask)

    #reflect vertical
    if np.random.rand() > 0.5:
        image = np.flipud(image)
        mask = np.flipud(mask)

    if np.random.rand() > 0.5:
        noise = np.random.normal(0,5,image.shape)
        image = np.clip(image+noise,0,255)

    return image,mask

def train_generator(x, y, batch_size,augment = True):
    num_samples = len(x)
    while True:
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)
            actual_batch_size = end - start
            out_img = np.zeros((actual_batch_size, tile_size, tile_size, 3), dtype='float32')
            out_mask = np.zeros((actual_batch_size, tile_size, tile_size, class_count), dtype='int32')
            for i, idx in enumerate(indices[start:end]):
                img = x[idx].copy()
                mask = y[idx].copy()
                if augment:
                    img, mask = augmented_image_mask(img,mask)
                out_img[i] = x[idx] / 255.0
                out_mask[i] = norm_mask(y[idx])
            yield out_img, out_mask


#Загрузка данных

file_dlg = tkinter.Tk()
file_dlg.withdraw()

source_img_folder = filedialog.askdirectory(title="Укажите директорию с исходными изображениями") + '/'
source_mask_folder = filedialog.askdirectory(title="Укажите директорию с исходными масками") + '/'
source_texture_folder = filedialog.askdirectory(title="Укажите директорию с текстурами исходных изображений") + '/'

print("Директория исходных изображений:", source_img_folder)
print("Директория исходных масок:", source_mask_folder)
print("Директория исходных текстур:", source_texture_folder)

file_names = os.listdir(source_img_folder)

source_images, source_masks, source_textures = [], [], []

for f in file_names:
    if f.endswith('.bmp'):
        img = io.imread(source_img_folder + f)
        mask = io.imread(source_mask_folder + f)
        tex = io.imread(source_texture_folder + f)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        source_images.append(img)
        source_masks.append(mask)
        source_textures.append(tex)

tile_size = 128
# Синтез изображений с текстурами
for i in range(len(source_images)):
    img = source_images[i]
    tex = source_textures[i]
    haralick_map = haralic.sum_of_squares_feature(img)
    haralick_map = haralick_map / haralick_map.max()
    rows, cols = img.shape
    new_img = np.zeros((rows, cols, 3))
    new_img[:, :, 0] = img
    new_img[:, :, 1] = tex
    new_img[:, :, 2] = haralick_map
    source_images[i] = new_img

print(f"Нарезка исходных данных на фрагменты размером {tile_size}x{tile_size} ...")
img_set, mask_set = cropping_data_set(source_images, source_masks)
print("Нарезка исходных данных завершена ...")

class_count = 2
batch_size = 2

# Разделяем на train, val, test (70/15/15)
num_samples = len(img_set)
indices = np.arange(num_samples)
np.random.shuffle(indices)

train_end = int(0.7 * num_samples)
val_end = int(0.85 * num_samples)

train_idx = indices[:train_end]
val_idx = indices[train_end:val_end]
test_idx = indices[val_end:]

x_train = [img_set[i] for i in train_idx]
y_train = [mask_set[i] for i in train_idx]

x_val = [img_set[i] for i in val_idx]
y_val = [mask_set[i] for i in val_idx]

x_test = [img_set[i] for i in test_idx]
y_test = [mask_set[i] for i in test_idx]

print(f"Train: {len(x_train)}, Val: {len(x_val)}, Test: {len(x_test)}")

epochs_count = int(input("Введите количество эпох: "))

#Модель

model = UNet((tile_size, tile_size, 3), batchnorm=True, dropout=0, out_ch=class_count)
print("Архитектура модели:")
print(model.summary())

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss=weighted_binary_crossentropy(weight_black=1.3, weight_white=1.0),
    metrics=['accuracy']
)

weights_file = 'homogeneous_field_panchrome.weights.h5'
if os.path.isfile(weights_file):
    model.load_weights(weights_file)

model_checkpoint = ModelCheckpoint(weights_file, monitor='val_loss', verbose=1, save_best_only=True, save_weights_only=True)
early_stopping = EarlyStopping(monitor='val_loss', min_delta=0.001, patience=5, verbose=1, mode='min')

#Обучение

train_gen = train_generator(x_train, y_train, batch_size)
val_gen = train_generator(x_val, y_val, batch_size)

history = model.fit(
    train_gen,
    validation_data=val_gen,
    steps_per_epoch = (len(x_train) + batch_size - 1) // batch_size, # ceil вместо floor
    validation_steps = (len(x_val) + batch_size - 1) // batch_size,
    epochs=epochs_count,
    callbacks=[model_checkpoint, early_stopping]
)
#График функции потерь

plt.figure(figsize=(8,6))
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.xlabel('Эпоха')
plt.ylabel('Потери')
plt.legend()
plt.title('Функция потерь train/val')
plt.show()

#Тестирование

test_gen = train_generator(x_test, y_test,batch_size)
pred_masks = []
for i in range(len(x_test)):
    img_input = x_test[i][np.newaxis, ...] / 255.0
    pred = model.predict(img_input)
    pred_class = np.argmax(pred[0], axis=-1)
    pred_masks.append(pred_class)

# Сохраняем предсказания как изображения
os.makedirs('predicted_masks', exist_ok=True)
for i, mask in enumerate(pred_masks):
    mask_img = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
    mask_img[mask==1] = [255,255,255]  # однородный
    mask_img[mask==0] = [0,0,0]        # неоднородный
    io.imsave(f'predicted_masks/mask_{i}.bmp', mask_img)

# Сохранение модели

tf.saved_model.save(model, "homogeneous_field_panchrome_savedmodel")
print("Модель успешно сохранена в формате TensorFlow SavedModel")
print("Предсказания сохранены в папке 'predicted_masks'")