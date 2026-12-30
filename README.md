# DCAE: Don't Care About Encoders

Official code for the DCAE paper.

Two lightweight projectors, one per modality, are trained on a sequence of class-incremental tasks **while the underlying encoders change** (e.g. from CLIP/CLAP to SigLIP/M2D-CLAP to ImageBind). The projected embeddings stay compatible over time: queries encoded with the current model can search a gallery that was encoded with an older one, without re-encoding it.

![Overview of DCAE](assets/method.png)

*DCAE across two tasks s < t. Adapters map the features of frozen encoders into a shared representation space. Fixed simplex-ETF prototypes act as class anchors, while relational matching and supervised contrastive distillation preserve the structure of the encoders and the knowledge of previous tasks.*

| Dataset | Tasks | Encoders (vision / audio) |
|---|---|---|
| AVE | 4 | CLIP/CLAP → SigLIP/CLAP → SigLIP/M2D-CLAP → ImageBind |
| VGGSound-100 | 10 | CLIP/CLAP (1-3) → SigLIP/CLAP (4-6) → SigLIP/M2D-CLAP (7-8) → ImageBind (9-10) |
| MSCOCO | 4 | CLIP/CLAP (1-2) → ImageBind (3-4), with captions in place of audio |

## Installation

The code uses Python 3.12 and PyTorch 2.10. Create the conda environment with:

```bash
conda env create -f environment.yml
conda activate dcae
```

Or install the packages in an existing environment with `pip install -r requirements.txt`. Newer versions of PyTorch and setuptools can break ImageBind.

Training only needs the first group of packages in `requirements.txt`. The following steps are only needed to extract the embeddings yourself.

**ImageBind** (code and [weights](https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth)):

```bash
pip install git+https://github.com/facebookresearch/ImageBind.git@53680b02d7e37b19b124fa37bae4b6c98c38f5be
mkdir -p checkpoints
curl -L -o checkpoints/imagebind_huge.pth https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth
```

**M2D-CLAP** (code and weights). Keep the name of the checkpoint folder, as the model settings are read from it:

```bash
curl -L -o src/models/portable_m2d.py https://raw.githubusercontent.com/nttcslab/m2d/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3/examples/portable_m2d.py
curl -L -o m2dclap.zip https://github.com/nttcslab/m2d/releases/download/v0.5.0/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip
unzip m2dclap.zip -d checkpoints && rm m2dclap.zip
```

The other encoders are downloaded from Hugging Face on first use.

## Data

Datasets are read from `data/` (change it with `--data-root`):

```
data/
├── ave/
│   ├── trainSet.txt, valSet.txt, testSet.txt   # official AVE splits
│   ├── AVE/<video id>.mp4                      # only for extraction
│   └── embeddings/{train,val,test}/<encoder>/<video id>.<second>.pt
├── vggsound/
│   ├── {train,val,test}_dataset.csv            # columns: id,label
│   ├── videos/<id>.mp4                         # only for extraction
│   └── embeddings/<encoder>/<id>.pt
└── mscoco/
    ├── mscoco.csv                              # columns: image_id,img_path,caption,class,split
    ├── ...                                     # images, at the img_path of the csv; only for extraction
    └── embeddings/{images,text}/<encoder>/<image_id>.pth
```

- For AVE and VGGSound, `<encoder>` is `clip`, `siglip` or `vision` (ImageBind) for images, and `clap`, `m2dclap` or `audio` (ImageBind) for audio. For MSCOCO, it is `clip` or `imagebind` for images, and `clap` or `imagebind` for text.
- In `mscoco.csv`, every image has a single caption and class, and `split` is `train2014` or `val2014`. The validation images are divided equally into queries and gallery.
- For AVE and VGGSound, classes are numbered and assigned to tasks by order of appearance, which must be the same in all three splits.

### Extracting the embeddings

```bash
scripts/extract.sh ave        # or vggsound, mscoco
```

Or one encoder at a time, with `clipclap`, `siglip`, `m2dclap` or `imagebind`:

```bash
python src/extract_features.py --dataset ave --encoder clipclap
```

Images are the middle frame of the segment (AVE) or video (VGGSound). ImageBind only receives the first ~2 seconds of audio.

## Training and evaluation

```bash
scripts/train.sh ave a2v          # datasets: ave, vggsound, mscoco
scripts/train.sh vggsound v2a     # a2v: audio queries, visual gallery; v2a: the opposite
```

For MSCOCO, `a` stands for the captions. Further options are passed on to `src/mmalign.py`, for example:

```bash
scripts/train.sh ave a2v --seed 0 --save-checkpoints --run-name my_run
```

The experiment name is built from the settings, e.g. `ave_a2v_tasks4_mem700_ep250_bs64_cil100_rel1_distil0.1_seed0`. You can set it yourself with `--experiment-name`.

## Acknowledgements

This repository builds on [ImageBind](https://github.com/facebookresearch/ImageBind), [M2D](https://github.com/nttcslab/m2d), [CLIP](https://github.com/openai/CLIP), [CLAP](https://github.com/LAION-AI/CLAP) and [SigLIP 2](https://huggingface.co/google/siglip2-base-patch32-256). The distillation loss is inspired by [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362) and adapted from [SupContrast](https://github.com/HobbitLong/SupContrast). We thank the authors for publishing their code.

## Citation

```bibtex
@inproceedings{radu2027dcae,
  title = {{Don't Care About Encoders: Encoder-Agnostic Class-Incremental Cross-Modal Retrieval}},
  author = {Radu, Andrei and Biondi, Niccolò and Neacșu Nicolae, Ana and Sebe, Nicu},
  booktitle = {{International Conference on Learning Representations (ICLR)}},
  year = {2027}
}
```
