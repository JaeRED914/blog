---
title: "3D Gaussian Splatting for Real-Time Radiance Field Rendering (3DGS)"
description: "3D Gaussian을 이용한 명시적 Radiance Field 표현, Adaptive Density Control, Differentiable Rasterizer에 대한 논문 리뷰"
tags:
  - PaperReview
  - 3DVision
  - 3DReconstruction
  - GaussianSplatting
  - ComputerGraphics
draft: false
---

# 3D Gaussian Splatting (3DGS)

- **Paper:** 3D Gaussian Splatting for Real-Time Radiance Field Rendering
- **Authors:** Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis
- **Published:** SIGGRAPH 2023 / ACM Transactions on Graphics
- **Paper:** [arXiv:2308.04079](https://arxiv.org/abs/2308.04079)
- **Project Page:** [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- **Code:** [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)

## 0. Overview

3D Gaussian Splatting (이하 3DGS)은 여러 시점에서 촬영한 이미지를 바탕으로 장면의 Radiance Field를 학습하고, 새로운 시점에서 고품질의 이미지를 실시간으로 렌더링하는 방법이다.

기존 NeRF는 연속적인 Radiance Field를 최적화하고, 이미지의 각 픽셀에 대응하는 Ray 위에서 여러 지점을 샘플링하여 색상을 합성한다. 높은 렌더링 품질을 얻을 수 있지만, 많은 샘플링과 함수 평가가 필요하다는 문제가 있다.

3DGS에서는 장면을 학습 가능한 3D Gaussian의 집합으로 명시적으로 표현한다. 각각의 Gaussian을 이미지 평면에 투영하고, 깊이에 따라 정렬한 후 Alpha Blending을 수행한다. 신경망의 가중치 대신 Gaussian의 위치, 크기, 회전, 불투명도, 색상 등을 직접 최적화하며, 학습 중 Gaussian의 개수까지 조절한다.

### Overall Pipeline

```mermaid
flowchart TD
    A["Multi-view Images"] --> B["SfM / COLMAP"]
    B --> C["Sparse Point Cloud"]
    B --> D["Camera Parameters"]
    C --> E["Initialize 3D Gaussians"]
    E --> F["Project and Rasterize"]
    D --> F
    F --> G["Rendered Image"]
    A --> H["Image Loss"]
    G --> H
    H --> I["Backpropagation / Adam"]
    I --> J["Adaptive Density Control"]
    J --> E
    E --> K["Optimized Gaussian Scene"]
    K --> L["Real-time Novel View Synthesis"]
```
![pipeline](🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/006.png)

학습은 다음과 같은 과정으로 진행된다.

1. SfM을 통해 얻은 Sparse Point Cloud와 카메라 파라미터를 준비한다.
2. 각 3D Point에 Gaussian을 초기화한다.
3. 특정 학습 시점에서 Gaussian을 2D 이미지 평면에 투영하고 렌더링한다.
4. 렌더링 이미지와 실제 촬영 이미지를 비교하여 Loss를 계산한다.
5. Backpropagation을 통해 Gaussian의 파라미터를 최적화한다.
6. 필요한 Gaussian을 생성하고 불필요한 Gaussian을 제거하는 Adaptive Density Control을 일정 주기마다 수행한다.
7. 학습 완료 후 새로운 카메라 시점에서 최적화된 Gaussian을 실시간으로 렌더링한다.

### Main Contributions

| Contribution | 핵심 아이디어 |
| --- | --- |
| **Anisotropic 3D Gaussian Representation** | 장면을 크기와 방향을 갖는 Gaussian으로 명시적으로 표현한다. |
| **Optimization with Adaptive Density Control** | Gaussian의 파라미터뿐 아니라 개수와 공간적 분포도 최적화한다. |
| **Fast Differentiable Rasterizer** | Tile 기반 정렬과 GPU 병렬 처리를 통해 빠른 렌더링 및 역전파를 수행한다. |

중요한 것은 단순히 Gaussian을 사용했다는 것이 아니라, **Representation, Optimization, Rendering을 서로 적합하게 설계하여 높은 품질과 실시간 렌더링을 동시에 달성했다는 점**이다.

---

## 1. Related Work

### 1.1 NeRF and Radiance Fields

Radiance Field는 공간상 위치와 관찰 방향에 따른 외관을 표현한다. 기본적인 NeRF에서는 신경망을 이용하여 공간 좌표와 관찰 방향에 대응하는 색상 및 Volume Density를 얻는다.

$$
F_\theta(\mathbf{x},\mathbf{d})\rightarrow
(\mathbf{c},\sigma)
$$

- $\mathbf{x}\in\mathbb{R}^3$: 3D 공간상의 위치
- $\mathbf{d}$: 관찰 방향
- $\mathbf{c}$: RGB 색상
- $\sigma$: Volume Density

각 픽셀에 대응하는 Ray를 따라 여러 위치를 샘플링하고, 각 샘플의 색상과 밀도를 합성하는 Volumetric Ray Marching을 사용한다.

연속적이고 미분 가능한 표현은 장면 최적화에 유리하지만, 렌더링에 많은 함수 평가가 필요하고 빈 공간까지 샘플링할 수 있다는 문제가 있다. InstantNGP, Plenoxels 등은 이를 가속하였으나 논문 발표 당시 품질과 속도 사이의 Trade-off가 존재했다.

### 1.2 Point-Based Rendering

Point-Based Rendering은 장면을 연결 관계가 없는 점 또는 점 기반 Primitive의 집합으로 표현하고, 이를 이미지 평면에 투영하는 방식이다.

단순한 점을 투영하는 경우 Holes, Aliasing, 불연속적인 렌더링 등의 문제가 발생할 수 있다. 이러한 문제를 완화하기 위해 Splatting에서는 점을 원, 타원 등의 유효 면적을 가지는 Primitive로 표현한다.

기존 Neural Point-Based Rendering 연구는 Point Cloud에 Neural Feature를 저장한 뒤 CNN을 통해 이미지를 생성하기도 했다. 그러나 Dense Multi-View Stereo (MVS)에 의존하는 경우 Texture가 부족하거나 반사가 심한 영역에서 초기 Geometry의 품질이 저하될 수 있으며, CNN 기반 렌더링은 시점 간 일관성 문제도 발생할 수 있다.

3DGS는 Dense MVS가 아닌 Sparse SfM Point Cloud에서 시작하며, 별도의 이미지 생성 CNN 없이 Gaussian을 직접 투영하고 합성한다.

> Radiance Field는 무엇을 표현하는가에 대한 개념이고, Point-Based Rendering은 어떻게 렌더링하는가에 대한 개념이다. 따라서 3DGS는 두 범주에 모두 해당한다.

### 1.3 Volume Rendering and Alpha Blending

논문 Section 2.3의 핵심은 NeRF의 Volume Rendering과 Point-Based Alpha Blending이 동일한 형태의 Image Formation Model을 가진다는 것이다.

NeRF에서 Ray 위의 $i$번째 샘플은 색상 $\mathbf{c}_i$, 밀도 $\sigma_i$, 샘플링 구간 길이 $\delta_i$를 가진다.

$$
\mathbf{C}
=\sum_{i=1}^{N}T_i
\left(1-e^{-\sigma_i\delta_i}\right)\mathbf{c}_i,
\qquad
T_i=\exp\left(-\sum_{j=1}^{i-1}\sigma_j\delta_j\right)
$$

여기서 $\alpha_i$를 다음과 같이 정의하자.

$$
\alpha_i=1-e^{-\sigma_i\delta_i}
$$

그러면 이전 샘플들을 통과한 비율인 Transmittance는

$$
T_i=\prod_{j=1}^{i-1}e^{-\sigma_j\delta_j}
=\prod_{j=1}^{i-1}(1-\alpha_j)
$$

로 표현할 수 있다. 이를 대입하면,

$$
\boxed{
\mathbf{C}=\sum_{i=1}^{N}\mathbf{c}_i\alpha_i
\prod_{j=1}^{i-1}(1-\alpha_j)
}
$$

가 된다. 이는 깊이에 따라 정렬된 Point Primitive의 Alpha Blending 수식과 동일한 형태이다.

예를 들어 빨강, 초록, 파랑 Gaussian이 카메라에서 가까운 순서대로 존재하고 각각의 Alpha가 0.5, 0.6, 0.8이라면 최종 색상은 다음과 같다.

$$
\begin{aligned}
\mathbf C &=0.5\mathbf c_1+
(1-0.5)0.6\mathbf c_2\\
&\quad +(1-0.5)(1-0.6)0.8\mathbf c_3\\
&=0.5\mathbf c_1+0.3\mathbf c_2+0.16\mathbf c_3
\end{aligned}
$$

남은 투과율은 0.04이며, 배경이 있다면 이 비율만큼 배경색을 추가한다.

앞쪽 Gaussian의 불투명도가 높을수록 뒤쪽 Gaussian의 색상 기여도는 감소한다. 따라서 Alpha Blending에서는 합성 순서가 중요하다.

| | NeRF | 3DGS |
| --- | --- | --- |
| Scene Representation | 기본 NeRF: Implicit | Explicit Gaussian Primitives |
| Rendering Direction | Pixel → 3D Space | 3D Space → Pixel |
| Rendering | Ray Marching | Rasterization / Splatting |
| 합성 대상 | Ray 위의 샘플 | 화면에 투영된 Gaussian |
| Alpha 결정 방식 | Volume Density 및 샘플 구간 | 2D Gaussian 값 및 Opacity |

두 방식은 합성 수식의 형태는 같지만, 실제 공간 모델과 Alpha를 구하는 방식은 다르다. 3DGS는 이 공통점을 활용하여 Volumetric Rendering의 최적화 특성과 Point-Based Rendering의 속도상 이점을 결합한다.

---

## 2. Differentiable 3D Gaussian Splatting

*Corresponds to Section 4.*

### 2.1 Why 3D Gaussians?

기존 Point-Based Representation에서는 표면의 법선(Normal)을 이용하여 점 주변에 작은 원형 또는 타원형 표면 요소를 정의하기도 한다.

그러나 Sparse SfM Point Cloud에서 정확한 표면 법선을 추정하기는 어렵다. 부정확한 법선을 초기화한 뒤 이를 최적화하는 과정 역시 복잡해질 수 있다.

저자들은 별도의 표면 법선 없이도 3D 공간에서 크기와 방향을 표현할 수 있고, 2D 평면에 투영하기 용이하며 미분 가능한 3D Gaussian을 선택했다.

하나의 Gaussian은 다음과 같은 파라미터를 가진다.

$$
G_i=(\boldsymbol\mu_i,\mathbf{s}_i,\mathbf{q}_i,o_i,\mathbf{h}_i)
$$

| Parameter | Description |
| --- | --- |
| $\boldsymbol\mu_i$ | 3D Mean (Position) |
| $\mathbf{s}_i$ | 각 Principal Axis 방향의 Scale |
| $\mathbf{q}_i$ | Rotation을 나타내는 Quaternion |
| $o_i$ | 학습되는 Opacity |
| $\mathbf{h}_i$ | View-dependent Color를 위한 Spherical Harmonics Coefficients |

3D 공간에서 Gaussian 함수는 다음과 같이 정의된다.

$$
G(\mathbf{x})=
\exp\left(
-\frac12(\mathbf{x}-\boldsymbol\mu)^T
\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)
\right)
$$

일반적인 정규분포의 확률밀도함수와 달리, 위 식에는 정규화 상수가 포함되지 않는다. 렌더링에서는 이 Gaussian의 2D 투영에 별도로 학습된 Opacity를 곱한다.

### 2.2 Covariance Matrix

공분산 행렬은 Gaussian의 방향과 퍼짐 정도를 결정한다.

$$
\Sigma=
\begin{bmatrix}
\operatorname{Var}(X)&\operatorname{Cov}(X,Y)&\operatorname{Cov}(X,Z)\\
\operatorname{Cov}(Y,X)&\operatorname{Var}(Y)&\operatorname{Cov}(Y,Z)\\
\operatorname{Cov}(Z,X)&\operatorname{Cov}(Z,Y)&\operatorname{Var}(Z)
\end{bmatrix}
$$

Covariance Matrix는 정의상 Positive Semi-Definite (PSD)이다.

$$
\mathbf{v}^T\Sigma\mathbf{v}
=\operatorname{Var}(\mathbf{v}^T\mathbf{X})\geq0
$$

3DGS에서는 $\Sigma^{-1}$이 필요하므로 퇴화하지 않은 3D Gaussian에 대해서는 Positive Definite (PD)인 공분산을 구성한다.

공분산 행렬의 성분을 직접 Gradient Descent로 업데이트할 경우 이러한 조건을 만족하지 않는 행렬이 생성될 수 있다.

따라서 저자들은 공분산 행렬을 Rotation Matrix와 Scaling Matrix의 곱으로 표현한다.

$$
\boxed{\Sigma=RSS^TR^T}
$$

$$
S=\operatorname{diag}(s_x,s_y,s_z)
$$

Scale에는 Exponential을 적용하여 양수로 만들고, Rotation은 정규화된 Quaternion으로 표현한다. 임의의 $\mathbf{v}\ne\mathbf{0}$에 대하여,

$$
\mathbf{v}^T\Sigma\mathbf{v}
=\left\|S^TR^T\mathbf{v}\right\|_2^2>0
$$

이므로 유효한 공분산이 구성된다.

공분산이 왜 이 형태를 가지는지는 표준 정규분포에 대한 선형변환으로도 설명할 수 있다.

$$
\mathbf{z}\sim\mathcal N(\mathbf 0,I),
\qquad
\mathbf{x}=\boldsymbol\mu+RS\mathbf{z}
$$

선형변환에 대한 공분산의 성질을 이용하면,

$$
\begin{aligned}
\operatorname{Cov}(\mathbf{x})
&=(RS)I(RS)^T\\
&=RSS^TR^T
\end{aligned}
$$

가 된다.

### 2.3 Geometric Interpretation: Ellipsoid and Eigendecomposition

공분산 행렬을 다음과 같이 다시 쓸 수 있다.

$$
\Sigma=R\Lambda R^T,
\qquad
\Lambda=
\begin{bmatrix}
s_x^2&0&0\\
0&s_y^2&0\\
0&0&s_z^2
\end{bmatrix}
$$

이는 실대칭 행렬의 Eigendecomposition과 동일한 형태이다.

- $R$의 각 열벡터: Gaussian의 Principal Axis 방향 (Eigenvectors)
- $\Lambda$의 각 대각 성분: 해당 축 방향의 분산 (Eigenvalues)
- $s_i=\sqrt{\lambda_i}$: 해당 축 방향의 표준편차 또는 Scale

Gaussian 중심에 대한 상대 위치를 Principal Axis 좌표계로 변환해 보자.

$$
\mathbf{y}=R^T(\mathbf{x}-\boldsymbol\mu)
$$

$R^{-1}=R^T$이므로 $\Sigma^{-1}=R\Lambda^{-1}R^T$이다. 따라서 Gaussian 지수부에 존재하는 Quadratic Form은

$$
\begin{aligned}
(\mathbf{x}-\boldsymbol\mu)^T\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)
&=\mathbf{y}^T\Lambda^{-1}\mathbf{y}\\
&=\frac{y_1^2}{s_x^2}
+\frac{y_2^2}{s_y^2}
+\frac{y_3^2}{s_z^2}
\end{aligned}
$$

로 표현된다.

이를 일정한 값 $k^2$로 놓으면,

$$
\frac{y_1^2}{(ks_x)^2}
+\frac{y_2^2}{(ks_y)^2}
+\frac{y_3^2}{(ks_z)^2}=1
$$

이라는 3D Ellipsoid 방정식을 얻을 수 있다.

즉, Gaussian의 동일한 함수값을 갖는 Level Set은 타원체를 형성한다. 모든 Scale이 같다면 Isotropic Gaussian이고, 방향마다 Scale이 다르다면 Anisotropic Gaussian이다. Anisotropic Gaussian을 이용하면 평면이나 가늘고 긴 구조에 맞게 뻗은 Primitive를 학습할 수 있다.

다만 Gaussian 자체가 경계가 명확한 불투명한 타원체인 것은 아니다. 타원체는 Gaussian의 등치면을 나타내며, 실제 함수값은 중심에서 멀어지면서 연속적으로 감소한다.

> [!tip] Change of Basis
> $\Sigma=R\Lambda R^T$를 단순한 행렬 분해 공식이 아닌 좌표계 변환으로 해석하면 이해하기 쉽다.
>
> 1. $R^T$: World Coordinate에서 Principal Axis Coordinate로 변환
> 2. $\Lambda$: 각 Principal Axis 방향에 분산(Squared Scale)을 적용
> 3. $R$: 결과를 World Coordinate로 다시 표현
>
> PCA 역시 공분산의 고유벡터를 데이터의 주요 분산 방향으로, 고유값을 그 방향의 분산으로 해석한다. PCA는 주어진 공분산으로부터 축과 분산을 분석하지만, 3DGS는 Scale과 Rotation을 학습하여 공분산을 구성한다.

### 2.4 Projection of 3D Gaussians

Gaussian을 렌더링하려면 World Space의 3D Gaussian을 이미지 평면의 2D Gaussian으로 투영해야 한다.

카메라 좌표계로의 변환을 다음과 같이 정의하자.

$$
\mathbf{x}_c=W\mathbf{x}+\mathbf{t}
$$

여기서 $W$는 Viewing Transformation의 선형 부분이다. Perspective Projection은

$$
\pi(X,Y,Z)=
\begin{bmatrix}
f_xX/Z+c_x\\
f_yY/Z+c_y
\end{bmatrix}
$$

으로 표현할 수 있다.

Perspective Projection은 비선형 변환이므로 Gaussian이 정확히 Gaussian으로 변환된다고 볼 수 없다. 따라서 Gaussian 중심 근방에서 1차 Taylor Approximation을 적용한다.

$$
\pi(\mathbf{x}_c)\approx \pi(\boldsymbol\mu_c)
+J(\mathbf{x}_c-\boldsymbol\mu_c)
$$

여기서 $J$는 투영 함수의 Jacobian이다.

$$
J=
\begin{bmatrix}
f_x/Z&0&-f_xX/Z^2\\
0&f_y/Z&-f_yY/Z^2
\end{bmatrix}
$$

이때 이미지 평면으로 투영된 Gaussian의 공분산은 다음과 같이 근사된다.

$$
\boxed{\Sigma_{2D}=JW\Sigma W^TJ^T}
$$

논문의 식 (5)에서는 확장된 국소 투영 Jacobian으로 공분산을 계산하고 깊이 차원에 해당하는 행과 열을 제외한다. 위 식은 이미지 좌표만을 대상으로 하는 $2\times3$ Jacobian을 사용해 같은 2D 공분산의 핵심을 표현한 것이다.

이로써 Gaussian마다 화면상의 중심 $\boldsymbol\mu'$와 타원 형태 $\Sigma_{2D}$를 얻을 수 있다.

### 2.5 Opacity and Spherical Harmonics

Gaussian의 학습 가능한 Opacity를 $o_i$라고 하면, 픽셀 $\mathbf{p}$에서의 Alpha는 다음과 같다.

$$
\alpha_i(\mathbf p)=o_iG_i^{2D}(\mathbf p)
$$

따라서 같은 Gaussian이라도 중심 근처에서는 영향이 크고, 중심에서 멀어질수록 영향이 작다.

또한 반사광처럼 관찰 방향에 따라 달라지는 색상을 표현하기 위해 Spherical Harmonics (SH)를 사용한다.

$$
\mathbf c_i(\mathbf d)=
\sum_{l=0}^{L}\sum_{m=-l}^{l}\mathbf h_{i,lm}Y_l^m(\mathbf d)
$$

학습 대상은 SH Basis 자체가 아닌 각 Basis의 Coefficient이다. 논문에서는 최대 3차 SH를 사용한다.

---

## 3. Optimization with Adaptive Density Control

*Corresponds to Section 5.*

### 3.1 Optimization

일반적인 실제 장면에서는 SfM을 통해 얻은 Sparse Point Cloud를 Gaussian의 초기 위치로 사용한다. 초기 Gaussian은 Isotropic하며, 논문에서는 가장 가까운 세 점까지의 거리 평균을 기준으로 Scale을 추정한다.

학습마다 하나의 카메라 시점을 선택하고, 현재 Gaussian으로 렌더링한 이미지 $\hat I$와 정답 이미지 $I$를 비교한다.

$$
\boxed{
\mathcal L=(1-\lambda)\mathcal L_1
+\lambda\mathcal L_{\mathrm{D\text{-}SSIM}}
}
$$

실험에서 $\lambda=0.2$를 사용한다.

- $\mathcal L_1$: 픽셀 단위 색상 차이 감소
- $\mathcal L_{\mathrm{D\text{-}SSIM}}$: 구조적 차이 감소

Stochastic Gradient 기반 최적화(Algorithm 1에서는 Adam)를 통해 Mean, Scale, Rotation, Opacity, SH Coefficients를 업데이트한다. Opacity에 Sigmoid, Scale에 Exponential을 적용한다.

3D Ground Truth가 없어도 여러 시점에서의 2D 이미지 오차를 줄이는 방향으로 장면을 학습한다. 원본 3DGS는 장면마다 이러한 최적화가 필요한 방식이다.

### 3.2 Adaptive Control of Gaussians

초기 SfM Point Cloud는 매우 Sparse하다. 기존 Gaussian의 파라미터만 변경해서는 모든 Geometry를 표현하기 어렵고, Gradient Descent 자체로는 Gaussian의 개수를 증가시키거나 감소시킬 수 없다.

이를 해결하기 위해 저자들은 Gaussian의 개수와 공간적 분포를 동적으로 조절한다. 여기서 Density는 NeRF의 Volume Density $\sigma$와 달리 단위 공간에 존재하는 Gaussian의 개수를 의미한다.

- **Under-reconstruction:** Gaussian이 부족하여 실제 구조의 일부를 표현하지 못하는 경우
- **Over-reconstruction:** 하나의 큰 Gaussian이 복잡한 구조를 지나치게 넓게 표현하는 경우

### 3.3 View-space Positional Gradient

정답 3D Geometry가 없으므로 Under/Over-reconstruction을 직접 판단할 수 없다.

저자들은 두 상황에서 모두 View-space Positional Gradient의 크기가 큰 경향이 있다는 점을 이용한다.

Gaussian의 화면상 중심을 $\mathbf p_i=(u_i,v_i)^T$라고 하면,

$$
\nabla_{\mathbf p_i}\mathcal L=
\begin{bmatrix}
\partial\mathcal L/\partial u_i\\
\partial\mathcal L/\partial v_i
\end{bmatrix}
$$

는 이미지에서 Gaussian의 위치를 조금 변경했을 때 Loss가 얼마나 민감하게 변하는지를 나타낸다.

여러 관측에서 Gradient의 크기를 누적하여 평균을 계산한다.

$$
\bar g_i=
\frac{1}{M_i}\sum_{k=1}^{M_i}
\left\|\nabla_{\mathbf p_{i,k}}\mathcal L_k\right\|_2
$$

$M_i$는 유효하게 관측된 횟수이다. 논문에서는 평균 Gradient 크기가 $\tau_{\mathrm{pos}}=0.0002$를 초과하는 Gaussian을 Densification의 후보로 선정한다.

이는 실제 Geometry 오류를 직접 측정하는 것이 아니라, 학습이 충분하지 않은 영역을 찾기 위한 경험적 지표(Heuristic)이다.

| Position Gradient | Scale | Operation |
| --- | --- | --- |
| 작음 | 무관 | Densification하지 않음 |
| 큼 | 작음 | Clone |
| 큼 | 큼 | Split |

**Gradient는 Gaussian을 추가할지, Scale은 어떤 방식으로 추가할지를 결정한다.** 
\
\
\
![](🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/007.png)
### 3.4 Clone

작은 Gaussian의 Position Gradient가 크면, 기존 Gaussian을 이동시키는 것만으로는 현재 영역과 새롭게 표현해야 할 영역을 모두 표현하기 어려울 수 있다.

따라서 Gaussian을 복제하여 기존 Primitive를 유지하면서 부족한 영역을 표현하도록 한다. 논문에서는 복제본과 위치 Gradient를 활용해 새로운 Geometry를 채우는 것으로 설명한다. 공개 구현에서는 동일한 위치와 속성을 복제하고 이후 최적화로 위치를 조정한다.

Clone은 기존 Gaussian의 개수와 장면의 표현 범위를 증가시키는 데 목적이 있다.

### 3.5 Split

큰 Gaussian의 Position Gradient가 크면 하나의 Primitive가 너무 넓은 영역을 표현하고 있어 세부 Geometry를 충분히 복원하지 못할 가능성이 있다.

이 경우 기존 Gaussian 하나를 두 개의 작은 Gaussian으로 대체한다.

$$
S_{\mathrm{new}}=\frac{S_{\mathrm{old}}}{\phi},
\qquad \phi=1.6
$$

초기 Rotation을 유지하면, 공분산은

$$
\begin{aligned}
\Sigma_{\mathrm{new}}
&=RS_{\mathrm{new}}S_{\mathrm{new}}^TR^T\\
&=\frac{1}{\phi^2}\Sigma_{\mathrm{old}}\\
&=\frac{1}{1.6^2}\Sigma_{\mathrm{old}}
\end{aligned}
$$

가 된다.

새로운 Gaussian의 중심은 기존 Gaussian을 Probability Density Function으로 사용하여 샘플링한다.

$$
\boldsymbol\mu_{\mathrm{new}}
\sim\mathcal N(\boldsymbol\mu_{\mathrm{old}},\Sigma_{\mathrm{old}})
$$

표준 정규분포에서 샘플링한 벡터에 기존 Scale과 Rotation을 적용하면,

$$
\mathbf z\sim\mathcal N(\mathbf 0,I)
$$

$$
\boxed{
\boldsymbol\mu_{\mathrm{new}}
=\boldsymbol\mu_{\mathrm{old}}+RS\mathbf z
}
$$

가 된다. 공분산 분해가 실제 샘플링에 어떻게 사용되는지 알 수 있는 부분이다.

Clone과 달리 기존 Gaussian은 제거한다.

$$
G_{\mathrm{old}}\rightarrow\{G_{\mathrm{new},1},G_{\mathrm{new},2}\}
$$

논문에서는 Clone을 표현 영역을 확장하는 동작, Split을 기존 영역을 세밀하게 나누는 동작으로 설명한다. 다만 $\phi=1.6$은 실험적으로 정한 값이며, 동일 등치면의 타원체 부피를 정확히 보존한다는 의미는 아니다.

### 3.6 Pruning and Opacity Reset

Gaussian의 개수가 무한정 증가하는 것을 방지하기 위해 불필요한 Gaussian을 제거한다.

- 학습된 Opacity가 임계값보다 작은 Gaussian
- World-space에서 지나치게 큰 Gaussian
- View-space에서 지나치게 큰 footprint를 갖는 Gaussian

입력 카메라 근처의 잘못된 Gaussian(Floaters)은 뒤쪽 Gaussian을 가려 학습을 방해할 수 있으며, 불필요한 Densification도 유발한다.

저자들은 이를 완화하기 위해 3000 Iteration마다 Opacity를 낮게 재설정한다. 이후 실제로 필요한 Gaussian은 다시 높은 Opacity를 얻고, 불필요한 Gaussian은 Pruning으로 제거될 수 있다.

| Operation | Period |
| --- | --- |
| Rendering / Loss / Parameter Update | 매 Iteration |
| Densification | Warm-up 이후 100 Iteration마다 |
| Pruning | Density Control 과정 |
| Opacity Reset | 3000 Iteration마다 |

---

## 4. Fast Differentiable Rasterizer for Gaussians

*Corresponds to Section 6.*

수백만 개의 Gaussian을 사용하더라도 이를 효율적으로 투영하고 합성하지 못하면 실시간 렌더링은 어렵다. 저자들은 GPU 기반 Tile Rasterizer를 설계하여 픽셀 단위의 반복적인 탐색과 정렬을 줄이고, 메모리 효율적인 역전파를 가능하게 했다.

### 4.1 Frustum Culling and 2D Projection

View Frustum은 현재 카메라에서 관측할 수 있는 공간의 범위이다. 논문에서는 Gaussian의 99% 신뢰 영역이 View Frustum과 교차하는 Gaussian을 유지한다.

Gaussian 중심이 Frustum 밖에 있어도 유효 범위가 시야 내부와 겹치면 렌더링에 기여할 수 있다. 또한 Near Plane에 지나치게 가깝고 시야에서 크게 벗어난 경우 투영 공분산이 수치적으로 불안정해질 수 있으므로 Guard Band를 사용하여 제외한다.

Culling은 현재 렌더링에서 제외하는 동작이며, 모델에서 Gaussian을 영구적으로 삭제하는 Pruning과는 다르다.

이후 앞서 설명한 공분산 투영을 통해 2D Mean, 2D Covariance, Depth 등을 계산한다.

### 4.2 Tile-based Rasterization

전체 이미지 평면을 $16\times16$ 픽셀의 Tile로 분할한다.

1920×1080 이미지의 경우,

$$
\left\lceil\frac{1920}{16}\right\rceil
\left\lceil\frac{1080}{16}\right\rceil
=8160
$$

개의 Tile이 생성된다.

특정 Gaussian은 이미지 전체가 아닌 투영된 주변 영역에만 유의미한 영향을 미친다. 따라서 Gaussian의 화면상 유효 범위와 중첩되는 Tile을 찾고 각 Tile에 해당 Gaussian을 참조하는 렌더링용 항목을 생성한다.

하나의 Gaussian이 여러 Tile에 겹치는 경우에도 Gaussian 자체를 복제하는 것이 아니라, 각 Tile에 대한 Gaussian Index를 생성한다. 이는 Adaptive Density Control의 Clone과는 다른 동작이다.

### 4.3 Depth Sorting

Alpha Blending은 합성 순서에 따라 결과가 달라지므로 Depth Sorting이 필요하다. 그러나 모든 픽셀에서 별도의 정렬을 수행하는 것은 비효율적이다.

저자들은 각 Gaussian-Tile 항목에 Tile ID와 View-space Depth를 결합한 64-bit Key를 할당한다.

```text
    Most Significant Bits           Least Significant Bits
+-----------------------------+-----------------------------+
|       Tile ID (32 bit)      |     Depth bits (32 bit)     |
+-----------------------------+-----------------------------+
```

$$
\mathrm{Key}=(\mathrm{TileID}\ll32)\;\mathbin{|}\;\mathrm{DepthBits}
$$

Tile ID를 상위 비트에 저장하여 한 번의 GPU Radix Sort로 Tile별 분류와 깊이 순서의 정렬을 동시에 수행한다.

예를 들어 정렬 전 목록이 다음과 같다고 하자.

| Tile ID | Gaussian | Depth |
| --- | --- | ---: |
| T2 | G1 | 5 |
| T1 | G1 | 5 |
| T2 | G2 | 2 |
| T1 | G3 | 1 |

정렬 후에는,

| Index | Tile ID | Gaussian | Depth |
| ---: | --- | --- | ---: |
| 0 | T1 | G3 | 1 |
| 1 | T1 | G1 | 5 |
| 2 | T2 | G2 | 2 |
| 3 | T2 | G1 | 5 |

와 같이 정렬된다. 따라서 각 Tile의 시작 및 끝 Index만 알면 해당 Tile의 렌더링에 필요한 Gaussian을 연속된 배열에서 조회할 수 있다.

단, Gaussian은 크기를 갖는 Primitive이고 정렬에는 중심의 깊이를 사용한다. 서로 교차하거나 크게 투영된 Gaussian은 픽셀마다 실제 앞뒤 관계가 다를 수 있으므로 이 방식은 근사적인 Visibility Sorting이다.

### 4.4 GPU Parallel Rasterization

각 Tile에 GPU Thread Block을 할당하고, 한 Thread는 기본적으로 한 픽셀을 처리한다.

| CUDA Concept | Role |
| --- | --- |
| Grid | 전체 Tile 처리 |
| Thread Block | 하나의 Tile |
| Thread | 하나의 Pixel |
| Shared Memory | 같은 Tile이 공유하는 Gaussian 데이터 |

하나의 Tile은 $16\times16=256$개의 픽셀로 이루어진다. Thread들이 협력하여 Gaussian 데이터를 Global Memory에서 Shared Memory로 가져온 뒤, 각 Thread는 자신의 픽셀에 대한 Alpha와 색상을 계산한다.

이를 통해 동일 데이터를 반복적으로 Global Memory에서 불러오는 비용을 감소시킬 수 있다.

### 4.5 Alpha Blending and Early Termination

각 픽셀의 Alpha를 $\alpha_i=o_iG_i^{2D}(\mathbf p)$로 구한 뒤, 가까운 Gaussian부터 Front-to-Back 방식으로 합성한다.

이번에는 $T_i$를 $i$번째 Gaussian까지 합성한 후의 투과율로 정의한다. (Section 1.3의 $T_i$는 $i$번째 샘플 직전의 투과율이었다.)

$$
\mathbf C_0=\mathbf 0,\qquad T_0=1
$$

$$
\mathbf C_i=\mathbf C_{i-1}+T_{i-1}\alpha_i\mathbf c_i
$$

$$
T_i=T_{i-1}(1-\alpha_i)
$$

마지막으로 남은 투과율만큼 배경색을 합성한다.

$$
\mathbf C=\mathbf C_N+T_N\mathbf c_{\mathrm{bg}}
$$

앞쪽 Gaussian들의 누적 불투명도가 높으면 뒤쪽 Gaussian의 기여도는 매우 작아진다. 따라서 누적 Opacity가 0.9999를 초과하려는 시점에서 합성을 종료한다(Early Termination).

각 픽셀은 독립적으로 합성을 종료할 수 있고, Tile의 모든 픽셀 처리가 끝나면 해당 Tile의 작업도 종료된다.

### 4.6 Fast Backpropagation

Gaussian의 파라미터를 최적화하기 위해서는 렌더링 결과를 통해 역전파할 수 있어야 한다.

예를 들어 Gaussian의 색상을 미분하기 위해서는 그 Gaussian까지의 누적 투과율이 필요하다.

$$
\frac{\partial\mathbf C}{\partial\mathbf c_i}
=T_{i-1}\alpha_i I_3
$$

일반적으로 Forward Pass에서 모든 중간 투과율을 저장해 두고 Backward Pass에서 사용할 수 있다. 하지만 수많은 픽셀에 대해 가변적인 개수의 Gaussian 정보를 모두 저장할 경우 메모리 소모가 크다.

이를 해결하기 위해 저자들은 Forward Pass에서 사용한 정렬 목록과 Tile Range를 재사용하고, 픽셀마다 최종 누적 투과율과 마지막 기여 위치 등의 정보를 저장한다.

Forward Pass에서

$$
T_i=T_{i-1}(1-\alpha_i)
$$

였으므로 Backward Pass에서는

$$
\boxed{T_{i-1}=\frac{T_i}{1-\alpha_i}}
$$

를 이용하여 이전 투과율을 복원할 수 있다.

Backward Pass는 Forward와 반대로 Back-to-Front 순서로 진행된다. 각 픽셀에서 Alpha를 다시 계산하고, 실제 합성에 기여하지 않은 Gaussian은 건너뛴다.

예를 들어 Alpha가 각각 0.5, 0.6, 0.8인 Gaussian을 합성했다면,

$$
T_0=1\rightarrow T_1=0.5\rightarrow T_2=0.2
\rightarrow T_3=0.04
$$

이고, 역순으로

$$
T_2=\frac{0.04}{0.2}=0.2,
\quad
T_1=\frac{0.2}{0.4}=0.5,
\quad
T_0=\frac{0.5}{0.5}=1
$$

을 구할 수 있다.

이를 통해 모든 중간 투과율을 저장하지 않으면서도 Gradient를 계산할 수 있으며, Gradient를 전달받는 Primitive 개수에 임의의 상한을 둘 필요가 없다. 여기서 일정한 메모리 Overhead는 픽셀별 추가 역전파 정보에 대한 설명이며, Gaussian 집합이나 정렬 목록 전체의 메모리가 일정하다는 뜻은 아니다.

Appendix C에서는 수치적 안정성을 위해 Alpha가 $1/255$보다 작은 합성은 건너뛰고 Alpha의 최댓값을 0.99로 제한한다.

### 4.7 전체 알고리즘 요약

아래는 논문의 Algorithm 1, 2를 바탕으로 재구성한 개념적인 Pseudocode이다.

<p align="center">
  <img src="🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/008.png" width="49%">
  <img src="🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/009.png" width="49%">
</p>


```python
gaussians = initialize_from_sfm(sparse_points)

for iteration in range(num_iterations):
    camera, target = sample_training_view()

    # Alg. 2: differentiable rasterization
    visible = frustum_cull(gaussians, camera)
    splats = project_to_2d(visible, camera)
    entries = assign_to_tiles(splats, tile_size=16)
    sorted_entries = radix_sort(entries, key=("tile_id", "depth"))
    ranges = identify_tile_ranges(sorted_entries)
    rendered = alpha_blend_tiles(sorted_entries, ranges, splats)

    # Alg. 1: optimization and densification
    loss = 0.8 * l1(rendered, target) + 0.2 * d_ssim(rendered, target)
    gradients = backward(loss)
    update_gaussian_parameters(gaussians, gradients)
    accumulate_view_space_gradient_statistics(gradients)

    if is_densification_iteration(iteration):
        clone_or_split(gaussians)
        prune(gaussians)

    if is_opacity_reset_iteration(iteration):
        reset_opacity(gaussians)
```

실제 구현에서는 CUDA 병렬 처리, 학습 스케줄, 통계 초기화 등 추가 세부 사항을 고려해야 한다.

---

## 5. Implementation, Results and Evaluation

*Corresponds to Section 7.*

### 5.1 Implementation

저자들은 PyTorch로 Gaussian의 최적화 로직을 구현하고, Rasterization에 Custom CUDA Kernel을 사용하였다. 정렬에는 NVIDIA CUB의 Radix Sort를 사용하며, SIBR 기반 Viewer로 실시간 렌더링을 구현하였다.

학습 초기에는 낮은 해상도에서 시작하여 250, 500 Iteration 이후 단계적으로 해상도를 높이는 Warm-up을 적용한다. 또한 SH 차수를 점진적으로 높여 View-dependent Appearance를 안정적으로 학습한다.

### 5.2 Quantitative Results

대표적인 평가 지표는 다음과 같다.

| Metric | Description |
| --- | --- |
| PSNR ↑ | 픽셀 단위 복원 정확도 |
| SSIM ↑ | 이미지의 구조적 유사도 |
| LPIPS ↓ | 지각적 이미지 차이 |
| FPS ↑ | 초당 렌더링 프레임 수 |
| Training Time ↓ | 장면 최적화에 필요한 시간 |
| Model Size ↓ | 학습된 파라미터를 저장하는 용량 |

다음은 논문 Table 1의 Mip-NeRF360 데이터셋 결과 중 대표 방법이다.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ | Train | Model Size |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Plenoxels | 23.08 | 0.626 | 0.463 | 6.79 | 25m 49s | 2.1 GB |
| InstantNGP-Big | 25.59 | 0.699 | 0.331 | 9.43 | 7m 30s | 48 MB |
| Mip-NeRF360 | **27.69** | 0.792 | 0.237 | 0.06 | 48h | 8.6 MB |
| 3DGS (7K) | 25.60 | 0.770 | 0.279 | **160** | 6m 25s | 523 MB |
| 3DGS (30K) | 27.21 | **0.815** | **0.214** | 134 | 41m 33s | 734 MB |

7K, 30K는 각각 7,000회, 30,000회 학습 Iteration을 의미한다. Mip-NeRF360의 해당 품질 지표는 원 논문의 보고값이며, 학습 시간과 자원 환경에는 차이가 있으므로 완전히 통제된 하드웨어 비교로 해석하지 않는다.

3DGS (30K)는 Mip-NeRF360보다 PSNR이 약간 낮으나 SSIM, LPIPS에서 좋은 결과를 얻었다. 특히 134 FPS의 높은 렌더링 속도를 달성했다. Tanks & Temples, Deep Blending에서도 높은 품질과 실시간 렌더링을 확인하였다(Table 1).

모든 품질 지표에서 항상 최고 성능을 달성했다는 것이 아니라, **기존 최고 수준의 이미지 품질에 근접하거나 이를 능가하면서 렌더링 속도를 크게 높였다는 것**이 실험의 핵심이다.

### 5.3 Ablation Study

논문 Table 3은 Truck, Garden, Bicycle 장면에서 각 구성 요소를 제거했을 때의 영향을 비교한다. 아래는 30K Iteration에서의 평균 PSNR이다.

| Configuration | PSNR ↑ |
| --- | ---: |
| Limited Backward Pass | 19.19 |
| Random Initialization | 20.42 |
| No Split | 23.90 |
| Isotropic Gaussian | 25.23 |
| No SH | 25.35 |
| No Clone | 25.91 |
| Full Model | **26.05** |

Gradient를 받는 Gaussian의 수를 제한하거나 SfM Initialization을 사용하지 않았을 때 품질 저하가 크게 나타난다. Split은 복잡한 영역의 세부 표현에 중요하며, Anisotropic Gaussian은 가늘고 방향성이 있는 구조를 더 효율적으로 표현할 수 있도록 한다.

### 5.4 Limitations

- **Unobserved Regions:** 충분히 관측되지 않은 영역에서는 Artifact가 발생할 수 있다.
- **Floaters / Splotchy Gaussians:** 잘못된 위치나 지나치게 큰 Gaussian이 생성될 수 있다.
- **Popping Artifacts:** 시점 변화 시 Gaussian의 Depth Order 또는 Culling 결과가 변화하며 갑작스러운 시각적 변화가 발생할 수 있다.
- **Memory Consumption:** 수많은 Gaussian 파라미터를 직접 저장하므로 높은 메모리 사용량을 요구한다. 논문 구현에서는 대규모 장면 학습 시 GPU 메모리가 20 GB를 초과할 수 있다.
- **Regularization:** 원본 방법에는 명시적인 Geometry Regularization이 부족하다.

---

## 6. Discussion and Conclusion

*Corresponds to Section 8.*

3DGS는 명시적인 3D Gaussian Primitive를 이용하더라도 높은 품질의 Radiance Field를 최적화할 수 있다는 것을 보여주었다. 특히 기존 GPU Rasterization의 원리를 활용하여 빠른 학습과 실시간 Novel View Synthesis를 달성했다.

이 논문에서 중요한 점은 Gaussian Representation 자체뿐만 아니라 최적화 과정에서 Gaussian 집합의 구조까지 변경하고, 표현에 맞춘 Rasterizer를 함께 설계했다는 것이다.

### 3D Reconstruction 관점에서

3DGS는 3D 장면을 복원하는 데 활용할 수 있지만, 원본 논문의 주된 목표는 정확한 Mesh 복원보다는 Novel View Synthesis이다. 2D 이미지가 잘 렌더링된다고 해서 실제 3D Geometry까지 항상 정확하게 복원되었다고 볼 수는 없다.

기존에 살펴본 COLMAP, DUSt3R와 비교하면 다음과 같이 구분할 수 있다.

| Method | Main Purpose | Output |
| --- | --- | --- |
| COLMAP (SfM) | 다중 시점의 기하학적 관계 복원 | Camera Pose, Sparse Points |
| DUSt3R | 이미지 간 3D Geometry 추정 및 정합 | Pointmaps, 3D Geometry |
| NeRF | Radiance Field 학습 및 Novel View Synthesis | 학습된 Field |
| 3DGS | 명시적 Radiance Field 표현 및 빠른 렌더링 | Optimized Gaussians |

개인적으로 흥미로운 부분은 공분산의 Eigendecomposition, 좌표계 변환, Projection Jacobian 등의 선형대수와 기하학적 개념이 서로 연결되어 실제 렌더링 및 Gaussian Sampling에 사용된다는 것이다.

또한 현재 관심 있는 3D Reconstruction과 XR 분야에서는 다음과 같은 연구 질문으로 이어질 수 있다.

- Gaussian을 활용하여 정확한 Surface와 Mesh를 복원할 수 있을까?
- SfM 초기화 의존성을 줄이거나 더 적은 입력 시점에서 안정적으로 장면을 복원할 수 있을까?
- Gaussian의 압축, 정렬, 렌더링을 개선하여 제한된 GPU 자원에서도 고품질의 XR 환경을 구현할 수 있을까?

이는 원본 논문에서 모두 해결된 문제가 아니라, 논문의 결과와 한계를 바탕으로 생각해 볼 후속 연구 방향이다.


> 본 글은 3DGS 원 논문(arXiv v1)의 Section 2–8, Appendix B–C 및 직접 작성한 학습 필기를 바탕으로 정리하였다. 수식과 알고리즘에 대한 설명은 이해를 돕기 위해 일부 재구성하였다.
