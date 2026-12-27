---
title: "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis (ECCV 2020)"
tags:
  - Paper-Review
  - 3D-Vision
  - Neural-Rendering
  - 3D-Reconstruction
---

- **Authors:** Ben Mildenhall et al.
- **Conference:** ECCV 2020
- **Paper:** [arXiv:2003.08934](https://arxiv.org/abs/2003.08934)
- **Project Page:** [NeRF](https://www.matthewtancik.com/nerf)

## 1. Introduction

NeRF(Neural Radiance Field)는 여러 시점에서 촬영한 이미지와 카메라 파라미터를 이용하여 **Novel View Synthesis**, 즉 실제로 촬영하지 않은 새로운 시점에서의 이미지를 생성하는 방법이다.

기존 Voxel 기반 방법은 3D 공간을 이산적인 격자로 표현하기 때문에 해상도가 증가할수록 메모리 사용량이 급격하게 증가한다. NeRF는 이러한 장면을 연속적인 5D 함수로 정의하고, 이를 MLP의 학습 파라미터에 암묵적으로 저장한다.

- **Input:** 3D Position $(x,y,z)$, 2D Viewing Direction $(\theta,\phi)$
- **Output:** Volume Density $\sigma$, View-dependent RGB Color $\mathbf{c}$
- **Network:** MLP (Fully Connected Network)

여기서 MLP는 이미지를 직접 입력받아 새로운 이미지를 출력하는 것이 아니라, **3D 공간의 특정 위치와 관찰 방향을 입력받아 밀도와 색상을 예측**한다.

예측한 값들을 고전적인 Volume Rendering으로 합성하면 2D 이미지를 얻을 수 있다. 이 과정은 미분 가능(Differentiable)하므로 렌더링된 이미지와 실제 이미지 사이의 오차를 최소화하는 방향으로 MLP를 최적화할 수 있다.

### Contributions

1. **Neural Radiance Field:** 복잡한 geometry와 appearance를 연속적인 5D 함수로 표현한다.
2. **Differentiable Volume Rendering:** 3D Ground Truth 없이 RGB 이미지로 장면을 최적화하며, Hierarchical Sampling으로 유효한 영역에 샘플을 집중한다.
3. **Positional Encoding:** MLP가 고주파수 함수를 더 잘 근사하도록 입력 좌표를 고차원 공간으로 변환한다.

## 2. Related Work

기존의 3D 표현 방식으로는 Mesh, Voxel Grid, Implicit Neural Representation 등이 있다.

Mesh는 표면과 topology를 직접 표현하기 때문에 복잡한 장면을 이미지 오차만으로 최적화하기 어려울 수 있다. Voxel Grid는 각 축의 해상도가 $n$이라면 저장 공간이 $O(n^3)$으로 증가한다.

NeRF는 고정된 3D 격자를 저장하는 대신, 임의의 공간 좌표에서 density와 radiance를 질의할 수 있는 연속적인 신경망을 사용한다.

## 3. Neural Radiance Field Scene Representation

NeRF는 3D 장면을 다음과 같은 함수로 표현한다.

$$
F_\Theta:(\mathbf{x},\mathbf{d})\rightarrow(\mathbf{c},\sigma)
$$

- $\Theta$: 학습할 MLP 파라미터
- $\mathbf{x}=(x,y,z)$: 3D Position
- $\mathbf{d}$: Viewing Direction
- $\mathbf{c}=(r,g,b)$: RGB Color
- $\sigma$: Volume Density

Viewing Direction은 2개의 자유도 $(\theta,\phi)$를 갖지만, 실제 네트워크에는 3차원 단위벡터 $\mathbf{d}$를 입력한다. 따라서 개념적으로는 5D 함수이다.

### Density와 Color의 예측

Density와 Color를 예측하는 방식은 서로 다르다.

$$
\sigma=\sigma_\Theta(\mathbf{x})
$$

$$
\mathbf{c}=\mathbf{c}_\Theta(\mathbf{x},\mathbf{d})
$$

MLP는 먼저 3D Position을 입력받고 Volume Density와 Feature Vector를 출력한다. 이후 해당 Feature Vector와 Viewing Direction을 결합하여 RGB Color를 계산한다.

```text
3D Position ──→ Geometry MLP ──→ Volume Density
                       │
                  Feature Vector
                       │
View Direction ────────┴──→ Appearance MLP ──→ RGB Color
```
<img src="🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/010.png" width=80% >\
동일한 공간의 geometry는 관찰 방향에 따라 달라지지 않아야 하지만, 표면에서 반사되는 빛의 색상은 관찰 방향에 따라 달라질 수 있다. 따라서 Density는 위치에만, Color는 위치와 관찰 방향 모두에 의존하게 하여 multi-view consistency를 유도하면서도 반사광과 같은 Non-Lambertian 효과를 표현한다.

Density $\sigma$는 광선이 해당 위치에서 얼마나 강하게 감쇠하는지를 나타내는 값이며, 그 자체가 불투명도(Opacity)나 확률은 아니다.

## 4. Volume Rendering with Radiance Fields

MLP로 얻은 3D 공간의 Density와 Color를 이용하여 최종 픽셀의 색상을 계산한다.

### 4.1. Camera Ray

카메라 중심에서 각 픽셀을 통과하는 광선을 다음과 같이 정의한다.

$$
\mathbf{r}(t)=\mathbf{o}+t\mathbf{d}
$$

- $\mathbf{o}$: Camera Origin
- $\mathbf{d}$: Ray Direction
- $t$: 광선을 따라 이동하는 거리 파라미터 (단위 방향벡터를 사용할 경우 거리)
- $t_n, t_f$: Near / Far Bounds

광선 위의 여러 3D 위치를 샘플링하여 각 좌표와 Viewing Direction을 MLP에 입력한다.

### 4.2. Continuous Volume Rendering

한 픽셀의 기대 색상은 다음과 같이 계산한다. (Eq. 1)

$$
C(\mathbf{r})=
\int_{t_n}^{t_f}
T(t)\sigma(\mathbf{r}(t))
\mathbf{c}(\mathbf{r}(t),\mathbf{d})\,dt
$$

$$
T(t)=\exp\left(
-\int_{t_n}^{t}\sigma(\mathbf{r}(s))\,ds
\right)
$$

- $C(\mathbf{r})$: 렌더링한 픽셀의 RGB Color
- $T(t)$: Transmittance. 광선이 $t$까지 감쇠하지 않고 도달할 확률
- $\sigma(\mathbf{r}(t))$: 해당 위치의 Volume Density
- $\mathbf{c}(\mathbf{r}(t),\mathbf{d})$: 해당 위치에서 관찰되는 Color

$T(t)\sigma(\mathbf{r}(t))dt$는 광선이 해당 미소 구간까지 도달한 후 그 구간에서 종료되는 확률로 해석할 수 있다.

따라서 앞쪽에 높은 Density의 물체가 존재하면 Transmittance가 감소하고, 뒤쪽 물체의 색상은 최종 픽셀에 거의 반영되지 않는다.

### 4.3. Discrete Volume Rendering

연속적인 적분을 직접 계산하기 어렵기 때문에, 광선 위의 점들을 샘플링하여 수치적으로 근사한다.

NeRF는 광선 구간을 $N$개의 동일한 길이의 구간으로 나누고 각 구간에서 무작위로 한 점을 선택하는 **Stratified Sampling**을 사용한다. (Eq. 2)

$$
t_i\sim\mathcal{U}\left[
t_n+\frac{i-1}{N}(t_f-t_n),
t_n+\frac{i}{N}(t_f-t_n)
\right]
$$

인접한 샘플 사이의 거리를 $\delta_i=t_{i+1}-t_i$라고 하면, 구간별 Density와 Color를 일정하다고 근사하여 다음 식을 얻는다. (Eq. 3)

$$
\hat{C}(\mathbf{r})=
\sum_{i=1}^{N}
T_i(1-\exp(-\sigma_i\delta_i))\mathbf{c}_i
$$

$$
T_i=\exp\left(-\sum_{j=1}^{i-1}\sigma_j\delta_j\right)
$$

### 4.4. Alpha Compositing

각 구간의 Opacity를 다음과 같이 정의한다.

$$
\alpha_i=1-\exp(-\sigma_i\delta_i)
$$

그러면 Transmittance는 다음과 같이 변환된다.

$$
\begin{aligned}
T_i
&=\exp\left(-\sum_{j=1}^{i-1}\sigma_j\delta_j\right)\\
&=\prod_{j=1}^{i-1}\exp(-\sigma_j\delta_j)\\
&=\prod_{j=1}^{i-1}(1-\alpha_j)
\end{aligned}
$$

따라서 최종 렌더링 수식은 다음과 같다.

$$
\boxed{
\hat{C}(\mathbf{r})=
\sum_{i=1}^{N}\mathbf{c}_i\alpha_i
\prod_{j=1}^{i-1}(1-\alpha_j)
}
$$

> **3D Gaussian Splatting과의 연결**
>
> 위 식은 3DGS의 Alpha Blending 수식과 동일한 front-to-back 합성 구조를 가진다. 다만 NeRF는 MLP에서 예측한 Density와 샘플 구간의 길이로 $\alpha_i$를 계산하지만, 3DGS는 화면에 투영된 Gaussian의 opacity 및 Gaussian 가중치를 사용한다.

## 5. Optimizing a Neural Radiance Field

기본적인 MLP와 Volume Rendering만으로는 고해상도의 복잡한 장면을 효율적으로 표현하기 어렵다. 이를 해결하기 위해 저자들은 Positional Encoding과 Hierarchical Volume Sampling을 추가한다.

### 5.1. Positional Encoding

일반적인 MLP는 저주파수 함수를 우선적으로 학습하려는 경향이 있다. 이를 **Spectral Bias**라고 한다.

3D 좌표를 그대로 입력하면 물체의 경계, 세밀한 texture 등 고주파수 변화를 표현하기 어렵기 때문에 입력 좌표를 다음과 같이 변환한다. (Eq. 4)

$$
\gamma(p)=\left(
\sin(2^0\pi p),\cos(2^0\pi p),
\ldots,
\sin(2^{L-1}\pi p),\cos(2^{L-1}\pi p)
\right)
$$

$\gamma$는 스칼라 입력을 $2L$차원 공간으로 변환하는 함수이며, 3D Position 및 Viewing Direction의 각 성분에 개별적으로 적용된다.

논문의 Encoding 설정은 다음과 같다.

| Input | $L$ | Encoding 차원 ($3\times2L$) |
| --- | ---: | ---: |
| Position $\mathbf{x}$ | 10 | 60 |
| Direction $\mathbf{d}$ | 4 | 24 |

위 차원은 논문 Eq. 4의 sin/cos 특징만 계산한 값이다. 원본 좌표까지 결합하는 구현에서는 각각 63차원, 27차원이 된다.

> Transformer에서도 유사한 형태의 Positional Encoding을 사용하지만 목적은 다르다.
>
> - Transformer: 토큰의 위치 및 순서 정보 제공
> - NeRF: 연속적인 공간 좌표를 고주파수 특징으로 변환하여 MLP의 함수 근사 능력을 개선

### 5.2. Hierarchical Volume Sampling

광선의 모든 위치를 균일하게 샘플링할 경우 빈 공간이나 이미 가려진 영역까지 반복적으로 MLP에서 계산해야 한다.

이를 해결하기 위해 NeRF는 두 개의 독립적인 신경망(Coarse Network, Fine Network)을 동시에 최적화한다.

#### (1) Coarse Network

광선 위에서 $N_c=64$개의 점을 Stratified Sampling하고 Coarse Network에 입력한다.

렌더링 수식을 가중합 형태로 표현하면 다음과 같다. (Eq. 5)

$$
\hat{C}_c(\mathbf{r})
=\sum_{i=1}^{N_c}w_i\mathbf{c}_i
$$

$$
w_i=T_i(1-\exp(-\sigma_i\delta_i))
=T_i\alpha_i
$$

$w_i$는 각 샘플의 색상이 최종 픽셀에 얼마나 기여하는지를 결정하는 가중치이다.

#### (2) Probability Distribution

각 가중치를 정규화하여 광선 위의 구간별 확률분포(PDF)를 구성한다.

$$
\hat{w}_i=\frac{w_i}{\sum_{j=1}^{N_c}w_j}
$$

이를 바탕으로 inverse transform sampling을 사용하여 렌더링 기여도가 큰 영역에서 더 많은 점을 샘플링한다.

#### (3) Fine Network

위 확률분포를 이용하여 $N_f=128$개의 점을 추가로 샘플링한다.

기존 점들과 추가한 점들을 합치고 광선상의 순서대로 정렬한 후 총

$$
N_c+N_f=64+128=192
$$

개의 점을 Fine Network에 입력하여 최종 픽셀의 색상을 계산한다.

**단순히 Density가 높은 곳만 샘플링하는 것이 아니라, Transmittance까지 반영하여 최종 이미지에 실질적으로 기여하는 영역을 집중적으로 샘플링한다는 것이 핵심이다.** 예를 들어 Density가 높더라도 이미 앞쪽 물체에 의해 완전히 가려진 영역은 가중치가 매우 낮다.

### 5.3. Loss Function

렌더링으로 계산한 픽셀의 색상과 실제 이미지의 픽셀 색상 사이의 Squared Error를 최소화한다. (Eq. 6)

$$
\mathcal{L}=\sum_{\mathbf{r}\in\mathcal{R}}
\left[
\left\|\hat{C}_c(\mathbf{r})-C(\mathbf{r})\right\|_2^2
+
\left\|\hat{C}_f(\mathbf{r})-C(\mathbf{r})\right\|_2^2
\right]
$$

- $\mathcal{R}$: 학습 배치의 Camera Rays
- $C(\mathbf{r})$: 실제 이미지의 픽셀 색상
- $\hat{C}_c(\mathbf{r})$: Coarse Rendering
- $\hat{C}_f(\mathbf{r})$: Fine Rendering

최종 색상은 Fine Network에서 얻지만 Coarse Network도 함께 학습한다. 이는 Coarse Network가 정확한 가중치 분포를 생성해야 Fine Sampling이 효과적으로 이루어지기 때문이다.

렌더링 과정이 미분 가능하므로 Backpropagation을 통해 두 MLP의 파라미터를 최적화한다. 이 과정에서 별도의 3D Ground Truth(Depth, Mesh, Point Cloud)는 필요하지 않으며, 실제 RGB 이미지와 해당 카메라의 Intrinsic/Extrinsic Parameters 및 장면 범위를 사용한다.

실제 장면에서는 COLMAP(SfM)을 이용하여 카메라 파라미터 등을 추정한다.

## 6. Overall Pipeline

1. Multi-view RGB Images 및 Camera Parameters를 준비한다.
2. 각 픽셀에 대한 Camera Ray를 생성하고 Coarse Sampling을 진행한다.
3. Positional Encoding을 적용하여 Coarse MLP에서 Density와 Color를 예측한다.
4. Volume Rendering을 수행하고 샘플별 가중치로 확률분포를 생성한다.
5. 해당 확률분포에서 점들을 추가로 샘플링하여 Fine MLP에 입력한다.
6. Fine Volume Rendering을 수행하여 픽셀 색상을 계산한다.
7. Coarse/Fine Rendering과 실제 이미지 사이의 Loss를 계산하고 두 MLP를 최적화한다.

학습이 완료되면 새로운 카메라 위치와 방향에서 Ray를 생성하여 Novel View Synthesis를 수행할 수 있다.

## 7. Results


<img src="🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/011.png">
논문의 Table 1에서 Realistic Synthetic 360° 데이터셋에 대한 비교 결과는 다음과 같다.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| SRN | 22.26 | 0.846 | 0.170 |
| Neural Volumes | 26.05 | 0.893 | 0.160 |
| LLFF | 24.88 | 0.911 | 0.114 |
| **NeRF** | **31.01** | **0.947** | **0.081** |

실제 Forward-Facing 데이터에서도 NeRF는 PSNR 26.50, SSIM 0.811을 달성하였다. 다만 LPIPS는 NeRF(0.250)보다 LLFF(0.212)가 더 낮았다.

### Ablation Study

논문의 Table 2를 보면 각 설계 요소가 렌더링 품질에 어떤 영향을 주는지 확인할 수 있다. (Realistic Synthetic 데이터셋 8개 장면 평균)

| Model | PSNR ↑ |
| --- | ---: |
| No Positional Encoding, View Dependence, Hierarchical Sampling | 26.67 |
| No Positional Encoding | 28.77 |
| No View Dependence | 27.66 |
| No Hierarchical Sampling | 30.06 |
| **Complete Model** | **31.01** |

Positional Encoding과 View-dependent Color의 도입이 복잡한 geometry 및 appearance를 표현하는 데 중요한 역할을 한다는 것을 확인할 수 있다.

## 8. Conclusion & Limitations

NeRF는 3D 공간을 MLP로 표현하고, Differentiable Volume Rendering을 통해 여러 시점의 2D RGB 이미지로부터 해당 공간의 geometry와 appearance를 학습할 수 있음을 보여주었다.

하지만 다음과 같은 한계가 존재한다.

- 장면마다 별도의 신경망 최적화가 필요하다.
- 원본 논문 기준 장면 하나의 학습에 NVIDIA V100 GPU로 약 1~2일이 걸린다.
- 각 픽셀의 광선마다 많은 MLP 질의가 필요하여 렌더링 속도가 느리다.
- 정확한 카메라 파라미터가 필요하고 기본 모델은 정적인 장면을 가정한다.
- Mesh나 Point Cloud를 직접 출력하지 않으며, 높은 렌더링 품질이 반드시 정확한 표면 복원을 보장하는 것은 아니다.

이러한 한계는 이후 Instant-NGP, 3D Gaussian Splatting 등의 빠른 최적화 및 렌더링 방법을 이해하는 배경이 된다.

## 9. Review

NeRF에서 개인적으로 중요하다고 생각하는 부분은 복잡한 MLP 구조가 아니라, **3D 장면을 연속적인 함수로 정의하고 2D 이미지의 렌더링 오차를 이용하여 최적화한다는 아이디어**이다.

특히 이전에 읽었던 3DGS와 비교하면 장면 표현 방식은 다르지만, 두 방법 모두 앞에서부터 색상과 불투명도를 합성하는 렌더링 원리를 공유한다.

| | NeRF | 3D Gaussian Splatting |
| --- | --- | --- |
| Scene Representation | Implicit Neural Field | Explicit 3D Gaussians |
| Rendering | Ray-based Volume Rendering | Gaussian Splatting |
| Optimization | MLP Parameters | Gaussian Parameters |
| Compositing | Alpha Compositing | Alpha Blending |

COLMAP이나 DUSt3R가 카메라 기하 및 3D 구조 복원에 초점을 맞춘다면, NeRF와 3DGS는 복원된 장면을 새로운 시점에서 사실적으로 렌더링하는 데 초점을 맞춘다.

3D Reconstruction 연구 관점에서는 좋은 Novel View Synthesis 성능과 정확한 Geometry Reconstruction을 구별하여 후속 연구를 살펴볼 필요가 있다.

