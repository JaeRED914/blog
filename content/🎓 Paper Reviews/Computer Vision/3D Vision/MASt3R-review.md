---
title: "[Paper Review] MASt3R: Grounding Image Matching in 3D (ECCV 2024)"
tags:
  - Paper
  - 3D-Vision
  - Image-Matching
  - 3D-Reconstruction
---

## 1. Introduction

- **Paper:** Grounding Image Matching in 3D with MASt3R
- **Authors:** Vincent Leroy, Yohann Cabon, Jerome Revaud
- **Conference:** ECCV 2024
- **Paper:** [arXiv](https://arxiv.org/abs/2406.09756)
- **Code:** [GitHub](https://github.com/naver/mast3r)

Image Matching은 서로 다른 이미지에서 동일한 3D 공간상의 점에 대응하는 픽셀을 찾는 문제이다. SfM, MVS, Visual Localization 등 다양한 3D Vision task의 기반이 된다.

기존의 Image Matching은 주로 2D 이미지 공간에서 수행되지만, 본질적으로 대응점은 동일한 3D 구조를 관측한 결과이다. 특히 viewpoint 변화가 크거나 반복적인 패턴이 존재하는 경우, 이미지의 외관만으로 정확한 대응점을 찾기 어렵다.

DUSt3R는 이러한 문제를 3D Pointmap Regression으로 접근하였다. 예측된 두 Pointmap이 동일한 좌표계에 존재하므로 3D 공간에서 가까운 점을 찾아 대응 관계를 얻을 수 있다. 그러나 Regression Error가 존재하고 Matching 자체를 직접 학습하지 않았기 때문에 정밀한 픽셀 대응에는 한계가 있다.

MASt3R는 DUSt3R의 3D Geometry 추론 능력을 유지하면서 Image Matching을 위한 별도의 Descriptor를 학습한다.

## 2. Contributions

- DUSt3R에 Dense Descriptor Head와 Matching Loss를 추가하여 3D-aware Image Matching을 수행한다.
- Fast Reciprocal Matching을 통해 Dense Matching의 높은 계산 복잡도를 줄인다.
- Coarse-to-Fine Matching을 통해 고해상도 이미지에서도 정밀한 대응점을 얻는다.
- Relative Pose Estimation, Visual Localization 및 MVS에서 활용 가능성을 검증한다.

## 3. Method

### 3.1. DUSt3R Framework

두 RGB 이미지 $I^1, I^2$를 입력받으며, 카메라 파라미터는 사전에 주어지지 않아도 된다.

$$
H^1=\operatorname{Encoder}(I^1),\qquad H^2=\operatorname{Encoder}(I^2)
$$

Shared ViT Encoder를 통과한 Feature는 Cross-Attention을 사용하는 Transformer Decoder에서 서로 정보를 교환한다.

$$
H'^1,H'^2=\operatorname{Decoder}(H^1,H^2)
$$

3D Head는 Encoder와 Decoder의 Feature를 결합하여 Pointmap과 Confidence Map을 예측한다.

$$
X^{1,1},C^1=\operatorname{Head}_{3D}^1([H^1,H'^1])
$$

$$
X^{2,1},C^2=\operatorname{Head}_{3D}^2([H^2,H'^2])
$$

$X^{a,b}\in\mathbb R^{H\times W\times3}$는 이미지 $a$의 각 픽셀에 대응하는 3D 좌표를 카메라 $b$의 좌표계로 표현한 Pointmap이다. 따라서 두 출력은 모두 첫 번째 카메라 좌표계에 존재한다.

#### Metric Scale Prediction

기존 DUSt3R의 Regression Loss는 예측값과 Ground Truth를 각각 정규화하여 Scale-invariant하게 구성된다.

$$
\ell_{\mathrm{regr}}(v,i)=\left\|\frac{X_i^{v,1}}{z}-\frac{\hat X_i^{v,1}}{\hat z}\right\|_2
$$

MASt3R에서는 metric Ground Truth가 존재할 경우 $z=\hat z$로 설정한다.

$$
\ell_{\mathrm{regr}}(v,i)=\frac{\|X_i^{v,1}-\hat X_i^{v,1}\|_2}{\hat z}
$$

이 경우 예측값의 절대적인 Scale 오차도 Loss에 반영된다. 단, 학습을 통해 metric scale을 추정하는 것이지 이미지 자체의 scale ambiguity가 수학적으로 사라지는 것은 아니다.

Confidence-aware Regression Loss는 기존 DUSt3R와 동일한 형태이다.

$$
\mathcal L_{\mathrm{conf}}=\sum_{v\in\{1,2\}}\sum_{i\in\mathcal V^v}\left(C_i^v\ell_{\mathrm{regr}}(v,i)-\alpha\log C_i^v\right)
$$

### 3.2. Matching Prediction Head and Loss

<img src="🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/012.png">
<br>
<br>
논문의 Figure 2에서 확인할 수 있듯이 MASt3R는 기존 3D Head와 병렬로 Descriptor Head를 추가한다.
<br><br>

```text
RGB Image Pair
       ↓
Shared ViT Encoder
       ↓
Transformer Decoder + Cross-Attention
       ↓
Encoder + Decoder Features
       ├── 3D Head → Pointmap + Confidence
       └── Descriptor Head → Dense Local Features
                                  ↓
                         Reciprocal Matching
```

#### Descriptor Head

$$
D^1=\operatorname{Head}_{\mathrm{desc}}^1([H^1,H'^1]),\qquad D^2=\operatorname{Head}_{\mathrm{desc}}^2([H^2,H'^2])
$$

Descriptor Head는 다음과 같이 구성된다.

```text
Encoder + Decoder Feature
           ↓
      Linear Layer
           ↓
          GELU
           ↓
      Linear Layer
           ↓
     Normalization
           ↓
     24-D Descriptor
```

$$
D^1,D^2\in\mathbb R^{H\times W\times24}
$$

각 픽셀에 24차원 Descriptor를 할당하며, 각 Descriptor의 L2 norm을 1로 정규화한다.

$$
\|D_i^1\|_2=\|D_j^2\|_2=1
$$

따라서 두 Descriptor의 내적은 Cosine Similarity와 동일하다.

$$
(D_i^1)^\top D_j^2=\cos\theta
$$

또한 정규화된 벡터에서는 Euclidean Distance를 최소화하는 것과 Cosine Similarity를 최대화하는 것이 동치이다.

$$
\|D_i^1-D_j^2\|_2^2=2-2(D_i^1)^\top D_j^2
$$

여기서 Descriptor는 3D 좌표 자체가 아니라 대응점을 구분하기 위한 학습된 Feature이다.

#### Matching Loss: InfoNCE

Ground Truth Correspondence는 동일한 3D 점에 대응하는 픽셀 쌍으로 정의한다.

$$
\hat{\mathcal M}=\{(i,j)\mid\hat X_i^{1,1}=\hat X_j^{2,1}\}
$$

실제 학습 데이터에서는 Ground Truth Pointmap의 reciprocal correspondence를 이용해 대응점을 생성한다.

Matching Loss는 양방향 InfoNCE 형태로 구성된다. 아래는 similarity가 클수록 score가 증가하도록 표기한 일반적인 형태이다.

$$
s(i,j)=\exp((D_i^1)^\top D_j^2/T),\qquad T>0
$$

$$
\mathcal L_{\mathrm{match}}=-\sum_{(i,j)\in\hat{\mathcal M}}\left[\log\frac{s(i,j)}{\sum_{k\in\mathcal P^1}s(k,j)}+\log\frac{s(i,j)}{\sum_{k\in\mathcal P^2}s(i,k)}\right]
$$

- Positive Pair: 동일한 3D 점에 대응하는 Descriptor
- Negative Pair: 다른 대응점 후보의 Descriptor
- $T$: Temperature parameter

Regression Loss는 예측 좌표가 GT에 가까워지도록 학습하는 반면, Matching Loss는 올바른 대응점의 상대적인 score를 높이도록 학습한다.

> 참고: arXiv v1의 식 (11)은 지수에 음의 부호를 포함하고 있다. 위 식은 정규화된 Descriptor의 similarity를 최대화하는 통상적인 InfoNCE 표기로 정리한 것이다.

최종 Loss는 다음과 같다.

$$
\boxed{\mathcal L_{\mathrm{total}}=\mathcal L_{\mathrm{conf}}+\beta\mathcal L_{\mathrm{match}}}
$$

즉, 3D Geometry Regression과 Image Matching이라는 두 task를 동시에 학습한다.

### 3.3. Fast Reciprocal Matching

Reciprocal Matching은 두 픽셀이 서로의 Nearest Neighbor일 때만 대응 관계로 인정하는 방식이다.

$$
\mathcal M=\{(i,j)\mid j=NN_2(D_i^1),\ i=NN_1(D_j^2)\}
$$

$$
NN_A(D_j^B)=\arg\min_i\|D_i^A-D_j^B\|_2
$$

기존 방식은 모든 픽셀을 비교하므로 $N=HW$일 때 $O(N^2)=O(H^2W^2)$의 계산 복잡도를 가진다.

MASt3R는 전체 픽셀 대신 규칙적인 grid에서 $k$개의 픽셀을 subsampling하여 시작한다.

$$
U^t\xrightarrow{NN_2}V^t\xrightarrow{NN_1}U^{t+1}
$$

만약 $U_n^t=U_n^{t+1}$이면 해당 픽셀 쌍은 reciprocal match이다. 수렴한 쌍은 결과에 저장하고 다음 iteration에서 제외한다. 나머지 점에 대해 동일한 과정을 반복한다.

<img src="🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/013.png" width=80%>
<br>
<br>

```text
Initial Subsample U⁰
       ↓ NN search (Image 2)
       V⁰
       ↓ NN search (Image 1)
       U¹
       ↓
U⁰ = U¹ ? → Yes: Collect match
       └── No: Repeat
```

고정된 Descriptor 차원과 제한된 반복 횟수를 기준으로 논문에서 제시한 복잡도는 다음과 같다.

$$
O(H^2W^2)\rightarrow O(kHW),\qquad k\ll HW
$$

모든 reciprocal match를 찾는 대신 최대 $k$개의 부분집합을 찾는다. 따라서 계산량이 줄어드는 대신 일부 대응점은 누락될 수 있다. 논문의 Figure 3에서는 대부분의 점이 약 5회의 iteration 내에 수렴하고, 적절한 subsampling이 outlier 감소와 pose estimation 성능 개선에도 도움이 됨을 보여준다.

### 3.4. Coarse-to-Fine Matching

Transformer Attention의 계산량은 token 수에 대해 quadratic하게 증가한다. MASt3R는 원본 설정에서 이미지의 긴 변을 512 pixel로 제한한다. 단순히 고해상도 이미지를 축소한 뒤 대응점을 확대하면 정밀도가 떨어질 수 있다.

이를 해결하기 위해 다음의 5단계를 수행한다.

1. **Coarse Matching:** 두 이미지를 축소하고 MASt3R로 대략적인 대응점을 찾는다.
2. **Window Cropping:** 원본 이미지를 긴 변이 512 pixel인 여러 window로 분할한다. 인접 window는 50% 겹치도록 설정한다.
3. **Window Pair Selection:** Coarse Correspondence를 기반으로 대응 가능성이 높은 window pair를 greedy하게 선택한다. 기존 coarse 대응점의 90%를 포함할 때까지 반복한다.
4. **Fine Matching:** 선택된 각 window pair에 MASt3R와 Fast Reciprocal Matching을 적용한다.
5. **Coordinate Recovery:** 각 window에서 얻은 대응점을 원본 이미지 좌표계로 변환한 뒤 결합한다.

핵심은 단순한 upscaling이 아니라 저해상도에서 얻은 대응 관계를 이용해 원본 해상도의 필요한 영역만 다시 matching하는 것이다.

## 4. Experimental Results

### 4.1. Training

| 항목 | 설정 |
| --- | --- |
| Backbone | DUSt3R (ViT-L Encoder, ViT-B Decoder) |
| Initialization | Pretrained DUSt3R checkpoint |
| Training datasets | 14 datasets (10개 metric GT 제공) |
| Image pairs per epoch | 650k |
| Epochs | 35 |
| Initial learning rate | $10^{-4}$ |
| LR schedule | Cosine |
| Batch size | 64 |
| Optimizer | AdamW |
| Descriptor dimension | 24 |
| Matching loss weight | $\beta=1$ |

다양한 해상도 및 시점에 대응할 수 있도록 random cropping 등의 augmentation을 수행한다.

### 4.2. Evaluation

MASt3R는 Map-free Relocalization, CO3D, RealEstate, Visual Localization 및 Dense MVS에서 평가되었다.

특히 Map-free Relocalization은 단일 reference image를 이용해 query camera의 상대적인 pose를 추정하는 문제이다. 큰 viewpoint 변화에 대응하는 Matching 능력과 metric depth 추정 능력이 중요하다.

논문의 Table 1에서 MASt3R의 자체 metric depth를 이용한 설정은 VCRE AUC 0.933, median translation error 0.36m, median rotation error 2.2°를 기록하였다. 이는 정확한 correspondence와 metric geometry가 함께 활용될 때의 장점을 보여준다.

## 5. Comparison with DUSt3R

| | DUSt3R | MASt3R |
| --- | --- | --- |
| Main goal | 3D Reconstruction | 3D-aware Image Matching |
| Input | Uncalibrated RGB images | Uncalibrated RGB image pair |
| Output | Pointmap + Confidence | Pointmap + Confidence + Descriptor |
| Matching | 3D Coordinate | Learned Descriptor 또는 3D Coordinate |
| Loss | Confidence-aware Regression | Regression + InfoNCE |
| Scale | Scale-invariant | Metric prediction 지원 |
| Fast Reciprocal Matching | X | O |
| Coarse-to-Fine Matching | X | O |
| Multi-view Global Alignment | 원본 논문에서 제안 | 본 논문에서는 binocular case에 집중 |

COLMAP이 Matching을 기반으로 Geometry를 복원하고, DUSt3R가 Geometry를 직접 예측하여 Matching을 유도한다면, MASt3R는 Geometry와 Matching을 함께 학습하는 방식이라고 볼 수 있다.

## 6. Conclusion

MASt3R의 핵심은 DUSt3R의 3D Geometry Regression을 제거하거나 대체하는 것이 아니라, 이를 기반으로 정밀한 Image Matching을 수행할 수 있도록 Descriptor Head와 Matching Loss를 추가한 것이다.

또한 Fast Reciprocal Matching과 Coarse-to-Fine Matching을 통해 실제 downstream task에서 Dense Matching을 효율적으로 활용할 수 있도록 하였다.

다만 원본 MASt3R 논문은 두 이미지의 matching에 집중하므로, 많은 이미지를 하나의 전역 좌표계로 정렬하는 SfM pipeline 전체를 해결하는 것과는 구분해야 한다. 이러한 다중 이미지 확장은 후속 연구인 MASt3R-SfM과 연결된다.

