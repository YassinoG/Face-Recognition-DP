# Face-Recognition-DP
A minimal, self-contained script (`faceid.py`) implementing a Siamese Neural Network (SNN) for face verification. This README explains the overall design, dependencies, and high-level workflow—no extra data or folders are required to publish this single file.

Paper for the documentation of Siamese Neural Network :
https://www.cs.cmu.edu/~rsalakhu/papers/oneshot1.pdf

1-Overview

This script uses:
- **MTCNN** for face detection  
- **MediaPipe FaceMesh** for optional landmark drawing  (468 3D face points 
- **TensorFlow/Keras** to build a Siamese neural network that learns a 512-dim embedding for each face  
- A simple **L1 distance** layer followed by a **sigmoid** output to decide if two faces match  

It supports:
a. **Collecting** live webcam images of an “anchor” subject and “positive” examples.  
b. **Building** and **loading** a Siamese network (skip full training if you supply checkpoints).  
c. **Verifying** a live input against stored verification images by thresholding similarity scores.

***********************************************

2-Workflow
a-Face Collection:
Capture anchor & positive examples via webcam.
Saved under data/anchor/ and data/positive/.

b-Dataset Preparation:
Automatically pairs anchor–positive (label=1) and anchor–negative (label=0).
Performs on-the-fly face cropping/alignment, resizing, normalization, and augmentation.

c-Model Definition:
Embedding network: 4× convolutional blocks → flatten → dropout → 512-dim sigmoid output.
Siamese head: applies the same embedding network to two inputs, computes absolute difference (L1), then a sigmoid classifier layer.

d-Training/Checkpointing
Uses AdamW, binary cross-entropy loss, and a Recall metric.
Checkpoints saved per epoch in training_checkpoints/.

e-Verification
Compares a new face (“input_image.jpg”) against all images in application_data/verification_images/.
Computes similarity scores and decides match vs. no-match based on two thresholds:
distance threshold (th_d, default 0.8)
verification ratio (th_v, default 0.6)

***********************************************

3-Key Components
crop_and_align()
Detects a face via MTCNN, adds padding, crops, or defaults to center crop. Resizes to 250×250.

preprocess_image(path)
TensorFlow wrapper: loads JPEG, applies crop_and_align(), and scales pixels to [0,1].

make_datasets()
Builds balanced train/val/test splits, applies data augmentation only on training data.

build_embedding() / build_siamese()
Constructs the core neural networks.

collect_images(), verify()
Interactive webcam loops for data collection and face verification.
