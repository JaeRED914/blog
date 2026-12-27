---
title: "DUSt3R: Geometric 3D Vision Made Easy (CVPR 2024)"
tags:
  - Paper-Review
  - 3D-Vision
  - 3D-Reconstruction
  - Transformer
description: "Pointmap Regression과 Global Alignment를 통한 카메라 파라미터 없는 3D Reconstruction."
---
![overview](🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/005.png)
## 1. Introduction

- **Paper:** DUSt3R: Geometric 3D Vision Made Easy
- **Authors:** Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris Chidlovskii, Jerome Revaud
- **Conference:** CVPR 2024
- [Paper (arXiv)](https://arxiv.org/abs/2312.14132) | [Project Page](https://dust3r.europe.naverlabs.com/) | [GitHub](https://github.com/naver/dust3r)

기존의 image-based 3D Reconstruction은 주로 Structure-from-Motion (SfM)과 Multi-View Stereo (MVS)를 결합하여 수행된다. 일반적인 과정은 다음과 같다.

```text
Feature Extraction → Feature Matching → Camera Pose Estimation
 → Triangulation → Bundle Adjustment → Dense Reconstruction
```

이 방식은 여러 기하학적 문제를 순차적으로 해결하기 때문에 각 단계에서 발생한 작은 오차가 후속 단계에 전달될 수 있다. 또한 입력 이미지가 적거나 카메라의 움직임이 충분하지 않은 경우, 반사 표면 등으로 인해 SfM이 실패할 수 있다.

한편, 3D 구조와 Camera Pose는 서로를 추정하는 데 도움이 되는 정보임에도 불구하고, 전통적인 파이프라인의 여러 단계는 그 관계를 충분히 활용하기 어렵다.

DUSt3R(Dense Unconstrained Stereo 3D Reconstruction)은 이러한 문제를 해결하기 위해 **카메라의 intrinsic, extrinsic parameter를 사전에 요구하지 않고 RGB 이미지로부터 3D Pointmap을 직접 예측**하는 방식을 제안한다.

### Contributions

- Monocular 및 binocular reconstruction을 하나의 네트워크로 수행한다.
- 픽셀과 3D 좌표의 관계를 보존하는 Pointmap을 scene representation으로 사용한다.
- 여러 이미지 쌍의 Pointmap을 하나의 좌표계로 정렬하는 Global Alignment를 제안한다.
- 동일한 모델로 depth estimation, camera pose estimation, visual localization 등의 downstream task를 수행할 수 있다.

## 2. Method

### 2.1. Pointmap

Pointmap은 각 이미지 픽셀에 대응하는 3차원 좌표를 저장하는 representation이다. 일반적인 Point Cloud와 달리 이미지의 픽셀 배열을 유지한다.

| Representation | Dimension | Pixel-wise information |
| --- | --- | --- |
| RGB Image | $W\times H\times 3$ | $(r,g,b)$ |
| Depth Map | $W\times H$ | $d$ |
| Pointmap | $W\times H\times 3$ | $(x,y,z)$ |

Pinhole Camera Model에서 depth map $D$와 intrinsic matrix $K$를 알고 있다면, 다음과 같이 Pointmap을 생성할 수 있다.

$$
X_{i,j}=K^{-1}
\begin{bmatrix}
iD_{i,j}\\
jD_{i,j}\\
D_{i,j}
\end{bmatrix}
$$

이는 다음의 perspective projection 식에 $K^{-1}$을 곱하여 얻은 **Back-projection**이다.

$$
D_{i,j}
\begin{bmatrix}
i\\j\\1
\end{bmatrix}
=K X_{i,j}
$$

여기서 depth $D_{i,j}$는 카메라 좌표계의 $z$ 성분이다. 이렇게 얻은 Pointmap은 해당 카메라의 좌표계에서 표현된다.

논문에서는 카메라 $n$에서 관측한 Pointmap을 카메라 $m$의 좌표계에서 표현한 것을 $X^{n,m}$으로 정의한다.

$$
X^{n,m}=P_mP_n^{-1}h(X^n)
\tag{1}
$$

- $P_n$: World-to-Camera extrinsic transformation
- $P_n^{-1}$: Camera-to-World transformation
- $h(x,y,z)=(x,y,z,1)^\top$: Homogeneous coordinate mapping

위 식은 camera $n$ → world → camera $m$ 순서의 좌표계 변환이다. 엄밀하게 역변환을 수행할 때는 $P_n=[R_n\mid t_n]$을 $4\times4$ 동차변환 행렬로 확장하여 역행렬을 취한다.

DUSt3R은 이미지 쌍 $(I^1,I^2)$에서 $X^{1,1}$과 $X^{2,1}$을 직접 예측한다. 두 Pointmap 모두 camera 1의 좌표계에서 표현되므로, 3D 구조와 두 카메라의 상대적인 공간 관계가 동시에 포함된다.

> **Key Idea.** 카메라 파라미터를 먼저 추정하여 3D 좌표를 계산하는 대신, 공통 좌표계의 3D 좌표를 먼저 예측한 뒤 필요한 기하학적 정보를 복원한다.

### 2.2. Network Architecture

DUSt3R은 CroCo의 Transformer architecture를 기반으로 구성된다.

$$
\mathcal F(I^1,I^2)
\longrightarrow
(X^{1,1},X^{2,1},C^{1,1},C^{2,1})
$$

여기서 $C^{v,1}\in\mathbb R^{W\times H}$은 각 Pointmap의 confidence map이다.

```text
Image 1                 Image 2
   ↓                       ↓
ViT Encoder            ViT Encoder   (shared weights)
   ↓                       ↓
Decoder 1 ←──────────→ Decoder 2     (cross-attention)
   ↓                       ↓
 Head 1                  Head 2
   ↓                       ↓
X¹,¹, C¹,¹              X²,¹, C²,¹
     └── Camera 1 coordinate frame ──┘
```

![netword](🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/004.png)  

**Encoder.** 두 이미지의 feature token을 동일한 weight를 공유하는 ViT encoder를 이용해 독립적으로 추출한다.

$$
F^1=\operatorname{Encoder}(I^1),\qquad
F^2=\operatorname{Encoder}(I^2)
$$

**Decoder.** 각 decoder block은 self-attention, cross-attention, MLP를 수행한다. Cross-attention을 통해 다른 이미지의 token 정보를 참조하므로 두 view의 공간적 관계를 함께 학습할 수 있다.

$$
\begin{aligned}
G_i^1&=\operatorname{DecoderBlock}_i^1(G_{i-1}^1,G_{i-1}^2)\\
G_i^2&=\operatorname{DecoderBlock}_i^2(G_{i-1}^2,G_{i-1}^1)
\end{aligned}
$$

초기 decoder token은 $G_0^1=F^1$, $G_0^2=F^2$이다.

**Regression Head.** 각각의 head에서 pixel-wise 3D coordinate와 confidence를 예측한다.

$$
\begin{aligned}
X^{1,1}, C^{1,1}&=\operatorname{Head}^1(G_0^1,\ldots,G_B^1)\\
X^{2,1}, C^{2,1}&=\operatorname{Head}^2(G_0^2,\ldots,G_B^2)
\end{aligned}
$$

네트워크 내부에 triangulation이나 epipolar constraint를 명시적으로 적용하지 않는다. 대신 기하학적으로 일관된 ground truth를 통해 geometry prior를 학습한다. 따라서 출력 자체가 항상 물리적으로 가능한 camera model을 만족하는 것은 아니다.

### 2.3. Training Objective

DUSt3R은 ground-truth pointmap을 이용한 supervised learning을 수행한다. Ground truth는 학습 데이터의 depth 및 camera parameters로 생성하지만, inference에서는 이 정보가 필요하지 않다.

#### 3D Regression Loss

예측 Pointmap과 ground truth 사이의 Euclidean distance를 최소화한다.

$$
\ell_{\mathrm{regr}}(v,i)=
\left\|
\frac{X_i^{v,1}}{z}
-
\frac{\bar X_i^{v,1}}{\bar z}
\right\|_2
\tag{2}
$$

- $v$: view index, $i$: pixel index
- $\bar X$: ground-truth Pointmap
- $\mathcal D^v$: view $v$의 ground truth가 정의된 유효 픽셀 집합
- $z,\bar z$: 각각 prediction과 ground truth의 scale normalization factor

이미지만으로는 절대적인 scene scale을 결정하기 어렵기 때문에 두 Pointmap의 유효한 3D 점 전체에 대해 원점으로부터의 평균 거리를 구한다.

$$
\operatorname{norm}(X^1,X^2)=
\frac{1}{|\mathcal D^1|+|\mathcal D^2|}
\sum_{v\in\{1,2\}}\sum_{i\in\mathcal D^v}\|X_i^v\|_2
\tag{3}
$$

$$
\begin{aligned}
z&=\operatorname{norm}(X^{1,1},X^{2,1})\\
\bar z&=\operatorname{norm}(\bar X^{1,1},\bar X^{2,1})
\end{aligned}
$$

두 view를 공동으로 정규화하여 상대적인 scale은 유지하면서 절대 scale의 모호성을 고려한다. 이는 실제 미터 단위 scale을 알아내는 것은 아니다.

#### Confidence-aware Loss

하늘, 반사 표면 등 3D 위치가 모호하거나 예측하기 어려운 픽셀도 존재한다. 이를 고려하기 위해 Pointmap과 함께 confidence를 학습한다.

$$
\mathcal L_{\mathrm{conf}}=
\sum_{v\in\{1,2\}}\sum_{i\in\mathcal D^v}
\left(
C_i^{v,1}\ell_{\mathrm{regr}}(v,i)
-\alpha\log C_i^{v,1}
\right)
\tag{4}
$$

첫 번째 항은 예측 오차가 큰 픽셀의 confidence를 낮추는 방향으로 작용하고, 두 번째 항은 모든 confidence를 무조건 낮추는 것을 방지한다. $\alpha$는 regularization hyperparameter이다.

단일 픽셀의 예측 오차를 고정하고 confidence에 대해 미분하면,

$$
\frac{\partial\mathcal L}{\partial C}
=\ell_{\mathrm{regr}}-\frac{\alpha}{C}
\quad\Rightarrow\quad C^*=\frac{\alpha}{\ell_{\mathrm{regr}}}
$$

이는 범위 제약을 무시한 경우의 최적값이다. 실제 모델은 $C=1+\exp(\tilde C)>1$로 제한되므로, 이 값이 1 이하일 경우 하한에 가까워지도록 작용한다.

Confidence에 대한 별도의 ground truth 없이 학습할 수 있다는 것이 특징이다. Confidence는 attention score 자체가 아니라 regression head가 예측한 신뢰도이며, 확률로 해석할 수는 없다.

### 2.4. Downstream Applications

Pointmap은 픽셀과 3D 좌표의 대응 관계를 유지하므로 별도의 task-specific network 없이 다양한 3D Vision 문제에 활용할 수 있다.

#### Point Matching

동일한 좌표계의 두 Pointmap에서 가까운 3D 점을 찾으면 두 이미지의 pixel correspondence를 구할 수 있다. 논문에서는 mutual nearest neighbor를 이용한다.

$$
\mathrm{NN}_{k}^{n,m}(i)=
\underset{j}{\arg\min}\,
\left\|X_j^{n,k}-X_i^{m,k}\right\|_2
$$

$$
\mathcal M_{1,2}=
\{(i,j)\mid i=\mathrm{NN}_1^{1,2}(j),j=\mathrm{NN}_1^{2,1}(i)\}
$$

이 결과는 relative pose estimation 및 visual localization에 활용할 수 있다. 다만 DUSt3R의 Global Alignment에 별도의 point matching이 반드시 필요한 것은 아니다.

#### Recovering Intrinsics

Principal point가 이미지 중심에 있고 square pixel이라고 가정하면, $f_x=f_y=f$이므로 focal length만 추정하면 된다.

$$
u-c_x=f\frac{x}{z},\qquad
v-c_y=f\frac{y}{z}
$$

카메라 자신의 좌표계에서 예측한 $X^{1,1}$과 pixel coordinate가 모두 주어져 있기 때문에 confidence-weighted optimization으로 focal length를 추정할 수 있다.

$$
f_1^*=\underset{f_1}{\arg\min}
\sum_{i,j}C_{i,j}^{1,1}
\left\|
\begin{bmatrix}i'\\j'\end{bmatrix}
-f_1\frac{
\begin{bmatrix}X^{1,1}_{i,j,0}\\X^{1,1}_{i,j,1}\end{bmatrix}
}{X^{1,1}_{i,j,2}}
\right\|_2
$$

여기서 $i'=i-W/2$, $j'=j-H/2$이다. Camera 2의 focal length는 입력 이미지 순서를 바꾸어 $X^{2,2}$를 예측한 후 동일한 방법으로 구할 수 있다.

#### Relative Pose Estimation

두 카메라 사이의 상대적인 pose를 다음과 같은 방법으로 추정할 수 있다.

1. Point Matching으로 2D correspondence를 구한 후 epipolar geometry로 pose를 추정.
2. 동일한 이미지의 Pointmap을 서로 다른 카메라 좌표계에서 예측하여 Procrustes Alignment 수행.
3. Pointmap의 2D-3D correspondence를 이용한 PnP-RANSAC.

Procrustes Alignment를 예로 들면,

$$
R^*,t^*=\underset{\sigma,R,t}{\arg\min}
\sum_i C_i^{1,1}C_i^{1,2}
\left\|\sigma(RX_i^{1,1}+t)-X_i^{1,2}\right\|_2^2
$$

다만 outlier에 민감할 수 있으므로 논문에서는 PnP-RANSAC을 보다 robust한 방법으로 제시한다.

#### Absolute Pose Estimation (Visual Localization)

기존에 2D-3D correspondence와 pose가 알려진 reference image $I^B$가 있고 새로운 query image $I^Q$가 주어졌다고 가정한다.

- Query와 reference 사이의 2D correspondence를 구하고 reference의 3D 좌표를 활용하여 PnP-RANSAC을 수행한다.
- 또는 두 이미지의 relative pose를 추정하고, reference의 predicted pointmap과 ground-truth pointmap 사이의 scale을 이용하여 world coordinate로 변환한다.

Depth estimation 역시 카메라 자신의 좌표계에 표현된 Pointmap의 $z$ 성분을 이용하면 가능하다.

### 2.5. Global Alignment

DUSt3R의 네트워크는 기본적으로 이미지 두 장을 입력받는다. 따라서 여러 이미지에 대해 각 pair의 Pointmap을 동일한 3D 공간으로 정렬하는 후처리 최적화가 필요하다.

#### Pairwise Graph

$N$개의 이미지에 대해 connectivity graph를 구성한다.

$$
G=(V,E)
$$

- Vertex $V$: 입력 이미지의 집합
- Edge $e=(n,m)\in E$: 관측 영역이 겹치는 이미지 쌍

Edge는 image retrieval을 사용하여 선택하거나, 모든 이미지 쌍을 네트워크에 통과시킨 후 평균 confidence를 기반으로 관련성이 낮은 pair를 제거하여 구성할 수 있다.

각 Edge에 대하여 네트워크를 실행하면 두 Pointmap과 confidence map을 얻는다. Graph 전체를 Transformer에 입력하는 것이 아니라 각 pair를 처리한 후 결과를 통합하는 구조이다.

#### Global Optimization

각 pair에서 예측한 Pointmap은 좌표계, scale, 예측 오차가 서로 다를 수 있다. 따라서 다음의 변수들을 정의한다.

| Variable | Description |
| --- | --- |
| $X^{v,e}$ | Pair $e$에서 예측한 view $v$의 Pointmap |
| $C^{v,e}$ | 해당 Pointmap의 confidence |
| $\chi^v$ | World coordinate에서 view $v$의 global Pointmap |
| $P_e=[R_e\mid t_e]$ | Pair에 적용할 rigid transformation |
| $\sigma_e>0$ | Pair의 scale factor |

$$
\boxed{
\chi^*=\underset{\chi,P,\sigma}{\arg\min}
\sum_{e\in E}\sum_{v\in e}\sum_{i=1}^{HW}
C_i^{v,e}\left\|\chi_i^v-\sigma_e P_e h(X_i^{v,e})\right\|_2
}
\tag{5}
$$

(논문 식 (5)에서는 동차좌표 변환 $h$를 표기상 생략한다.)

동일한 pair에서 예측된 두 Pointmap은 같은 좌표계에 속하므로 동일한 transformation과 scale을 적용한다. 이후 transformed Pointmap과 global Pointmap의 3D 거리 오차를 confidence로 가중하여 최소화한다.

예를 들어 이미지 A, B, C에서 $(A,B)$와 $(B,C)$를 선택했다고 가정하자. 각 pair는 이미지 B에 대한 Pointmap을 별도로 예측하지만, 최적화에서는 동일한 global Pointmap $\chi^B$를 공유한다.

```text
Pair (A, B) → Xᴬ, Xᴮ ─┐
                       ├── χᴮ (shared global pointmap)
Pair (B, C) → Xᴮ, Xᶜ ─┘
```

동일 이미지 B의 동일한 픽셀은 같은 장면의 3D 점을 나타내므로 별도의 feature matching 없이 픽셀 인덱스를 통해 대응시킬 수 있다.

모든 scale을 0으로 만들고 global Pointmap도 원점으로 붕괴시키면 loss가 작아지는 자명해가 발생할 수 있다. 이를 방지하기 위해 다음 제약조건을 부여한다.

$$
\prod_{e\in E}\sigma_e=1
$$

Gradient descent를 통해 $\chi,P,\sigma$를 최적화한다. 이때 네트워크의 weight와 pairwise prediction, confidence는 고정되어 있다. 여기서 Global은 전체 이미지 쌍을 고려한다는 의미이지 전역 최적해를 보장한다는 의미가 아니다.

#### Recovering Camera Parameters

Global Pointmap을 자유롭게 최적화하는 대신 Pinhole Camera Model을 만족하도록 다음과 같이 parameterize할 수 있다.

$$
\chi_{i,j}^n=
P_n^{-1}h\left(
K_n^{-1}
\begin{bmatrix}
iD_{i,j}^n\\
jD_{i,j}^n\\
D_{i,j}^n
\end{bmatrix}\right)
$$

이 경우 global optimization을 통해 개별 카메라의 pose $P_n$, intrinsic matrix $K_n$, depth map $D^n$을 함께 추정할 수 있다. 여기서 $P_n$은 개별 카메라 pose로 앞서 정의한 pairwise transformation $P_e$와 구분된다.

#### Comparison with Bundle Adjustment

| | Traditional Bundle Adjustment | DUSt3R Global Alignment |
| --- | --- | --- |
| Error | 2D Reprojection Error | 3D Point Distance |
| Observation | 2D feature correspondence | Pairwise Pointmap |
| Optimization | Camera parameters & 3D points | Global Pointmaps & pair transforms (camera parameterization 가능) |

기존 BA는 3D 점을 2D 이미지로 projection하여 관측 좌표와 비교하는 반면, DUSt3R은 이미 예측한 3D 좌표를 공통 공간에 정렬하며 3D 오차를 직접 최소화한다.

## 3. Overall Pipeline

```text
RGB Images
    ↓
Pairwise Graph
    ↓
DUSt3R Network (each image pair)
    ↓
Pairwise Pointmaps + Confidence Maps
    ├── Point Matching / Depth / Relative Pose
    ↓
Global Alignment (multi-view)
    ↓
Global Pointmaps / Camera Parameters / Dense 3D Reconstruction
```

이미지가 두 장이라면 공통 좌표계의 pairwise prediction을 바로 사용할 수 있고, 한 장이라면 동일한 이미지를 두 번 입력하는 방식으로 monocular reconstruction을 수행할 수 있다.

## 4. Experiments

논문에서는 8개 데이터셋에서 약 850만 개의 이미지 쌍을 확보하고, CroCo pretrained weight를 활용하여 네트워크를 학습한다. 기본 모델은 ViT-Large encoder, ViT-Base decoder, DPT head를 사용한다.

Downstream task에 대한 별도의 fine-tuning 없이 monocular/multi-view depth estimation, camera pose estimation, visual localization 및 MVS 성능을 평가한다.

### Multi-view Depth Estimation

논문 Table 3의 평균 Absolute Relative Error 비교이다. 값이 작을수록 좋다.

| Method | GT Pose / Intrinsics | Scale alignment | Mean Rel. Error |
| --- | --- | --- | ---: |
| COLMAP | O / O | None | 9.30 |
| Robust MVD Baseline | O / O | None | 6.30 |
| DUSt3R 224 (No CroCo) | X / X | Median | 9.37 |
| DUSt3R 224 | X / X | Median | 6.85 |
| DUSt3R 512 | X / X | Median | **4.73** |

DUSt3R은 카메라 파라미터 없이도 경쟁력 있는 depth estimation을 수행한다. 단, 절대 scale을 알 수 없기 때문에 평가 시 ground truth depth의 median을 이용하여 scale을 정렬한다. 따라서 위 방법들은 동일한 입력 및 평가 조건을 사용한 비교는 아니다. CroCo pretraining과 높은 입력 해상도의 효과도 확인할 수 있다.

### Dense 3D Reconstruction

논문 Table 4의 DTU benchmark 결과이다. 단위는 mm이며 값이 작을수록 좋다.

| Method | GT Cameras | Accuracy | Completeness | Overall |
| --- | --- | ---: | ---: | ---: |
| MVSNet | O | 0.396 | 0.527 | 0.462 |
| GeoMVSNet | O | 0.331 | 0.259 | 0.295 |
| DUSt3R 512 | X | 2.677 | 0.805 | 1.741 |

DUSt3R은 camera parameter 없이도 dense reconstruction을 수행할 수 있지만, 정밀한 복원에서는 ground-truth camera를 사용하는 기존 MVS보다 정확도가 낮다. 해당 평가에서는 복원 결과를 ground-truth 좌표계에 정렬했다. 명시적인 sub-pixel triangulation이 아닌 regression 기반의 접근이라는 점이 성능 차이의 주요 요인 중 하나다.

## 5. Limitations & Review

- **Scale Ambiguity:** 추가 정보 없이는 절대적인 metric scale을 보장할 수 없다.
- **Geometric Consistency:** 네트워크가 기하학적 제약을 직접 강제하지 않아 비물리적인 Pointmap을 출력할 수 있다.
- **Precision:** 정확한 calibration을 사용하는 MVS에 비해 정밀도에서 불리할 수 있다.
- **Scalability:** 모든 unordered pair를 평가하면 연산량이 $O(N^2)$로 증가한다. 따라서 대규모 장면에서는 적절한 pair selection이 필요하다.
- **Confidence:** 학습된 신뢰도이므로 높은 confidence가 항상 정확한 예측을 보장하지는 않는다.

이 논문에서 가장 인상적인 부분은 Transformer 자체보다 3D Reconstruction 문제를 **Pointmap Regression으로 재정의**했다는 점이다. 기존 SfM pipeline에서는 correspondence와 카메라 파라미터를 통해 3D 구조를 복원하지만, DUSt3R에서는 반대로 3D 구조를 먼저 예측하고 이를 이용하여 다양한 기하학적 정보를 추정한다.

또한 pointmap과 confidence를 예측하는 과정은 data-driven하게 수행하면서, 여러 view를 통합하는 과정에서는 명시적인 3D optimization을 사용한다. Learning-based approach와 geometric optimization을 결합하는 관점에서 의미 있는 연구라고 생각한다.


