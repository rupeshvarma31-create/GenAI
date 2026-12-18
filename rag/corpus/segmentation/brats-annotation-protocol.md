---
title: "BraTS Annotation Protocol"
source: "BraTS Challenge annotation guidelines (summary)"
task_type: segmentation
---

# BraTS Annotation Protocol

The BraTS (Brain Tumor Segmentation) challenge defines three nested tumor
sub-regions annotated on multi-sequence MRI. The Whole Tumor (WT) encompasses
all disease: the enhancing core, necrosis, and peritumoral edema, best seen on
FLAIR. The Tumor Core (TC) comprises the enhancing tumor plus the necrotic
core, excluding edema, visible on T1ce and T2. The Enhancing Tumor (ET) is the
region of gadolinium enhancement on T1ce. Segmentation performance is measured
by Dice score and 95th-percentile Hausdorff distance for each sub-region.
