import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import uuid
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mtcnn import MTCNN
from tensorflow.keras import Model, Input  # type: ignore
from tensorflow.keras.layers import (     # type: ignore
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, BatchNormalization, Layer
)
from tensorflow.keras.callbacks import (  # type: ignore
    ModelCheckpoint, ReduceLROnPlateau, CSVLogger
)
from tensorflow.keras.optimizers import AdamW  # type: ignore
from tensorflow.keras.metrics import Recall    # type: ignore

# ─── HYPERPARAMETERS ─────────────────────────────────────────────────────────────
IMAGE_SIZE     = (250, 250, 3)
BATCH_SIZE     = 16
EMBEDDING_DIM  = 512
DROPOUT_RATE   = 0.3
WEIGHT_DECAY   = 1e-5
LEARNING_RATE  = 1e-4
EPOCHS         = 0       # ← set to 0 to skip training
CHECKPOINT_DIR = 'training_checkpoints'

# ─── PATHS ────────────────────────────────────────────────────────────────────────
POS_PATH, NEG_PATH, ANC_PATH = 'data/positive', 'data/negative', 'data/anchor'
VERIF_DIR, INPUT_DIR         = 'application_data/verification_images', 'application_data/input_image'
for d in (POS_PATH, NEG_PATH, ANC_PATH, CHECKPOINT_DIR, VERIF_DIR, INPUT_DIR):
    os.makedirs(d, exist_ok=True)

# ─── MTCNN + Mediapipe FaceMesh Setup ─────────────────────────────────────────────
detector     = MTCNN()
mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_styles    = mp.solutions.drawing_styles
face_mesh    = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
)

'''
def crop_and_align(face_img: np.ndarray) -> np.ndarray:
    rgb    = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    dets   = detector.detect_faces(rgb)
    if not dets:
        h, w = face_img.shape[:2]
        c    = min(h, w)//2
        y, x = (h//2 - c//2, w//2 - c//2)
        crop = face_img[y:y+c, x:x+c]
    else:
        x,y,w_,h_ = dets[0]['box']
        pad        = int(0.2 * min(w_, h_))
        x0, y0     = max(0, x-pad), max(0, y-pad)
        x1         = min(face_img.shape[1], x+w_+pad)
        y1         = min(face_img.shape[0], y+h_+pad)
        crop       = face_img[y0:y1, x0:x1]
    return cv2.resize(crop, IMAGE_SIZE[:2])
'''
def crop_and_align(face_img: np.ndarray) -> np.ndarray:
    h, w = face_img.shape[:2]
    rgb  = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    dets = detector.detect_faces(rgb)

    if dets:
        x, y, bw, bh = dets[0]['box']
        pad_x = int(0.2 * bw)
        pad_y = int(0.2 * bh)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w, x + bw + pad_x)
        y1 = min(h, y + bh + pad_y)
        crop = face_img[y0:y1, x0:x1]
    else:
        side = min(h, w) // 2
        cx, cy = w//2, h//2
        x0, y0 = cx - side//2, cy - side//2
        crop = face_img[y0:y0+side, x0:x0+side]

    if crop.size == 0:
        side = min(h, w) // 2
        cx, cy = w//2, h//2
        crop = face_img[cy-side//2:cy+side//2,
                        cx-side//2:cx+side//2]

    return cv2.resize(crop, IMAGE_SIZE[:2])

def preprocess_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.numpy_function(crop_and_align, [img], tf.uint8)
    img.set_shape((*IMAGE_SIZE,))
    return tf.cast(img, tf.float32) / 255.0

# ─── DATA AUGMENTATION & DATASETS ────────────────────────────────────────────────
augmenter = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.2, fill_mode='reflect'),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomTranslation(0.1, 0.1, fill_mode='reflect'),
    tf.keras.layers.Lambda(lambda x: tf.image.random_brightness(x, 0.2)),
    tf.keras.layers.Lambda(lambda x: tf.image.random_saturation(x, 0.5, 1.5)),
])

def make_datasets():
    anc = tf.data.Dataset.list_files(f"{ANC_PATH}/*.jpg")
    pos = tf.data.Dataset.list_files(f"{POS_PATH}/*.jpg")
    neg = tf.data.Dataset.list_files(f"{NEG_PATH}/*.jpg")

    pos_count = tf.data.experimental.cardinality(pos).numpy()
    neg = neg.repeat(int(np.ceil(pos_count / tf.data.experimental.cardinality(neg).numpy())))
    neg = neg.take(pos_count)
    anc = anc.take(pos_count)

    pos_ds = tf.data.Dataset.zip((anc, pos, tf.data.Dataset.from_tensor_slices(tf.ones(pos_count))))
    neg_ds = tf.data.Dataset.zip((anc, neg, tf.data.Dataset.from_tensor_slices(tf.zeros(pos_count))))
    full   = pos_ds.concatenate(neg_ds)

    full = full.map(lambda a,b,l: ((preprocess_image(a), preprocess_image(b)), l),
                    num_parallel_calls=tf.data.AUTOTUNE)
    full = full.shuffle(1024)
    total = tf.data.experimental.cardinality(full).numpy()

    train = full.take(int(0.8 * total))
    rest  = full.skip(int(0.8 * total))
    val   = rest.take(int(0.5 * tf.data.experimental.cardinality(rest).numpy()))
    test  = rest.skip(int(0.5 * tf.data.experimental.cardinality(rest).numpy()))

    train = train.map(
        lambda inp, lab: ((augmenter(inp[0], training=True),
                           augmenter(inp[1], training=True)), lab),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return (
        train.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE),
        val.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE),
        test.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE),
    )

# ─── MODEL DEFINITION ─────────────────────────────────────────────────────────────
class L1Dist(Layer):
    def call(self, x1, x2): return tf.abs(x1 - x2)

def build_embedding():
    inp = Input(shape=IMAGE_SIZE)
    x   = inp
    for filters, kernel in [(64,10),(128,7),(128,4),(128,4)]:
        x = Conv2D(filters, kernel, activation='relu', padding='same',
                   kernel_regularizer=tf.keras.regularizers.l2(WEIGHT_DECAY))(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D()(x)
    x = Flatten()(x)
    x = Dropout(DROPOUT_RATE)(x)
    out = Dense(EMBEDDING_DIM, activation='sigmoid',
                kernel_regularizer=tf.keras.regularizers.l2(WEIGHT_DECAY))(x)
    return Model(inputs=inp, outputs=out, name='Embedding')

def build_siamese():
    emb  = build_embedding()
    in_a = Input(shape=IMAGE_SIZE)
    in_p = Input(shape=IMAGE_SIZE)
    ea   = emb(in_a)
    ep   = emb(in_p)
    d    = L1Dist()(ea, ep)
    out  = Dense(1, activation='sigmoid')(d)
    return Model([in_a, in_p], out, name='SiameseNet')

def collect_images():
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Collect (a=anchor, p=pos, q=quit)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Collect (a=anchor, p=pos, q=quit)", 800, 600)
    while True:
        ret, frame = cap.read()
        if not ret: break
        disp = frame.copy()
        dets = detector.detect_faces(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if dets:
            x,y,w_,h_ = dets[0]['box']
            pad       = int(0.2*min(w_,h_))
            x0, y0    = max(0,x-pad), max(0,y-pad)
            x1        = min(frame.shape[1], x+w_+pad)
            y1        = min(frame.shape[0], y+h_+pad)
            cv2.rectangle(disp, (x0,y0), (x1,y1), (0,255,0), 2)
        results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.multi_face_landmarks:
            for lm in results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=disp,
                    landmark_list=lm,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
                )
        cv2.imshow("Collect (a=anchor, p=pos, q=quit)", disp)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('a'):
            face = crop_and_align(frame)
            cv2.imwrite(os.path.join(ANC_PATH, f"{uuid.uuid4()}.jpg"), face)
        elif k == ord('p'):
            face = crop_and_align(frame)
            cv2.imwrite(os.path.join(POS_PATH, f"{uuid.uuid4()}.jpg"), face)
        elif k == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def verify(model, th_d=0.8, th_v=0.6):
    scores = []
    ip     = os.path.join(INPUT_DIR, 'input_image.jpg')
    for fn in os.listdir(VERIF_DIR):
        vp = os.path.join(VERIF_DIR, fn)
        ia = preprocess_image(ip); va = preprocess_image(vp)
        ia = tf.expand_dims(ia, 0); va = tf.expand_dims(va, 0)
        scores.append(model.predict([ia, va])[0,0])
    arr = np.array(scores)
    return arr, (np.sum(arr > th_d)/len(arr)) > th_v

if __name__ == "__main__":
    # 1) Collect anchors & positives
    collect_images()

    # 2) Build & compile
    train_ds, val_ds, test_ds = make_datasets()
    model = build_siamese()
    model.compile(
        optimizer=AdamW(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY),
        loss='binary_crossentropy',
        metrics=[Recall()]
    )

    # ▶️ Load the last .weights.h5 checkpoint if any
    ckpts = [f for f in os.listdir(CHECKPOINT_DIR)
             if f.startswith('ckpt_epoch') and f.endswith('.weights.h5')]
    if ckpts:
        # extract epoch numbers and pick the highest
        epochs_nums = [int(f.replace('ckpt_epoch','').replace('.weights.h5',''))
                       for f in ckpts]
        last_epoch  = max(epochs_nums)
        last_ckpt   = os.path.join(CHECKPOINT_DIR,
                                   f"ckpt_epoch{last_epoch:02d}.weights.h5")
        model.load_weights(last_ckpt)
        print(f"✅ Loaded weights from {last_ckpt}")
    else:
        print("⚠️  No checkpoint file found; starting from scratch")

    # 3) Train if needed
    if EPOCHS > 0:
        callbacks = [
            ModelCheckpoint(
                filepath=os.path.join(CHECKPOINT_DIR,
                                      "ckpt_epoch{epoch:02d}.weights.h5"),
                save_weights_only=True, save_freq='epoch'
            ),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=5, verbose=1),
            CSVLogger('training_log.csv')
        ]
        model.fit(train_ds, validation_data=val_ds,
                  epochs=EPOCHS, callbacks=callbacks)
        model.evaluate(test_ds)
        model.save('siamese_model.keras', include_optimizer=False)
        print(f"🏁 Training complete; checkpoints in {CHECKPOINT_DIR}")
    else:
        print("⏭️  Skipping training; using loaded checkpoint weights")

    # 4) Verification loop
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Verify (v=verify, q=quit)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Verify (v=verify, q=quit)", 800, 600)
    while True:
        ret, frame = cap.read()
        if not ret: break
        disp = frame.copy()
        dets = detector.detect_faces(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if dets:
            x,y,w_,h_ = dets[0]['box']
            pad       = int(0.2*min(w_,h_))
            x0, y0    = max(0,x-pad), max(0,y-pad)
            x1        = min(frame.shape[1], x+w_+pad)
            y1        = min(frame.shape[0], y+h_+pad)
            cv2.rectangle(disp, (x0,y0), (x1,y1), (0,255,0), 2)
        results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.multi_face_landmarks:
            for lm in results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=disp,
                    landmark_list=lm,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
                )
        cv2.imshow("Verify (v=verify, q=quit)", disp)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('v'):
            face = crop_and_align(frame)
            cv2.imwrite(os.path.join(INPUT_DIR, 'input_image.jpg'), face)
            scores, ok = verify(model)
            print("Scores:", scores, "Verified:", ok)
        elif k == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
