---
title: "Structure-from-Motion Revisited (CVPR 2016)"
tags:
  - Paper-Review
  - 3D-Vision
  - 3D-Reconstruction
  - SfM
description: "COLMAP의 기반이 되는 Incremental SfM 개선 방법을 정리한다."
---

## 1. Introduction

- **Paper** — [Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html)
- **Authors** — Johannes L. Schönberger, Jan-Michael Frahm
- **Conference** — CVPR 2016
- **Implementation** — [COLMAP](https://github.com/colmap/colmap)

Structure-from-Motion (SfM)은 여러 장의 2D 이미지로부터 카메라의 위치와 방향, 그리고 장면의 3D 구조를 추정하는 기술이다. 특히 Incremental SfM은 초기 이미지 쌍에서 시작하여 새로운 이미지를 등록하고 3D Point를 복원하는 과정을 반복한다.

기존 Incremental SfM은 잘못된 특징점 매칭, 부정확한 카메라 위치 추정, 누적 오차(Drift), 불완전한 복원 및 높은 연산 비용 등의 문제를 가진다. 본 논문은 이러한 문제를 해결하기 위한 다섯 가지 개선 방법을 제안한다.

## 2. Incremental SfM Pipeline

![Incemental SfM Pipeline](🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/001.png)
1. **Correspondence Search** — 이미지 간 특징점을 추출하고 매칭한 후 기하학적으로 검증한다.
2. **Initialization** — 적합한 이미지 쌍으로 초기 카메라 Pose와 3D 구조를 추정한다.
3. **Image Registration** — 기존 3D Point와 새로운 이미지의 2D 특징점 사이의 대응 관계를 이용해 카메라 Pose를 추정한다.
4. **Triangulation** — 서로 다른 시점에서 관측된 특징점으로 새로운 3D Point를 복원한다.
5. **Bundle Adjustment (BA)** — 카메라 파라미터와 3D Point의 좌표를 함께 최적화하여 재투영 오차를 최소화한다.

이미지 등록, 삼각측량, 최적화 과정을 반복하면서 복원 범위를 확장한다.

## 3. Contributions

### 3.1. Scene Graph Augmentation

<img src="🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/002.png" width=70%>\
**Problem.** 특징점이 많이 매칭된 이미지 쌍이라도 3D 복원에 적합하지 않을 수 있다. 예를 들어 카메라가 제자리에서 회전한 경우 충분한 시차가 존재하지 않아 깊이를 추정하기 어렵다.

**Method.** Fundamental Matrix, Essential Matrix, Homography 등의 기하학적 모델과 삼각측량 각도를 활용하여 이미지 쌍의 관계를 일반적인 3D 장면, 평면 장면, 순수 회전 등으로 분류한다. 워터마크나 테두리 때문에 잘못 연결된 이미지 쌍도 검출한다. 이러한 정보를 Scene Graph에 저장하고 초기 이미지 선택 및 삼각측량에 활용한다.

이를 통해 초기 복원과 이후 삼각측량의 안정성을 높인다.

### 3.2. Next Best View Selection


**Problem.** 기존에는 복원된 3D Point와 대응되는 특징점이 많은 이미지를 우선적으로 등록했다. 그러나 특징점이 이미지의 특정 영역에 집중되어 있다면 카메라 Pose 추정이 불안정할 수 있다.

<img src="🎓%20Paper%20Reviews/Computer%20Vision/3D%20Vision/images/003.png" width=70%>\
**Method.** Multi-resolution Pyramid를 이용하여 이미지를 여러 해상도의 격자로 분할하고 특징점이 존재하는 격자의 수를 평가한다. 특징점의 개수와 공간적 분포를 함께 고려한 점수를 계산하여 다음에 등록할 이미지를 선택한다.

score는 다음과 같이 계산한다.
$$
K_l = 2^l, \qquad l=1,\ldots,L
$$

$$
S_i = \sum_{l=1}^{L} w_l C_{i,l}
$$

$$
w_l = K_l^2
$$

- $K_l$ — Pyramid 레벨별 격자의 한 변 크기
- $C_{i,l}$ — 이미지 $i$의 레벨 $l$에서 특징점이 존재하는 격자 개수
- $w_l$ — 레벨별 가중치
- $S_i$ — 이미지 $i$의 최종 점수

$$
i^* = \underset{i}{\arg\max}\ S_i
$$
이를 통해 PnP 기반 카메라 Pose 추정의 안정성을 개선한다.

### 3.3. Robust and Efficient Triangulation

**Problem.** 여러 이미지의 대응점을 연결한 Feature Track에 잘못된 매칭이 포함되면 서로 다른 3D Point의 관측점이 하나의 Track으로 합쳐질 수 있다. 기존 방식은 이들을 분리하여 복원하기 어렵고 계산 비용도 높았다.\
(Featuer Track : 여러 이미지의 특징점 연결 관계를 이용. A와 B가 매칭되고 B와 C가 매칭된다면 A와 C 사이의 대응 관계도 확보할 수 있음)

**Method.** RANSAC을 통해 두 관측점을 샘플링하고 삼각측량으로 3D Point 후보를 생성한다. 삼각측량 각도, 양의 깊이, 재투영 오차를 기준으로 후보를 검증하고 가장 많은 Inlier가 지지하는 Point를 복원한다. 이후 해당 Inlier를 제외한 나머지 관측점에 대해 동일한 과정을 재귀적으로 수행한다.

이를 통해 잘못 합쳐진 Feature Track에서도 여러 3D Point를 복원할 수 있으며, 샘플링을 통해 계산 비용도 줄일 수 있다.

**Triangulation(삼각측량)**

$$
X_{ab} = \tau(\bar{x}_a,\bar{x}_b,P_a,P_b),
\qquad a \neq b
$$

- $\tau$ — 삼각측량 함수 (DLT)
- $\bar{x}_a,\bar{x}_b$ — 정규화된 이미지 좌표
- $P_a,P_b$ — 카메라 Pose
- $X_{ab}$ — 복원된 3D Point


**Triangulation Angle**

$$
\cos\alpha =
\frac{(t_a-X_{ab})^T(t_b-X_{ab})}
{\|t_a-X_{ab}\|_2\|t_b-X_{ab}\|_2}
$$


**Positive Depth (Cheirality Constraint)**

$$
d =
\begin{bmatrix}
p_{31} & p_{32} & p_{33} & p_{34}
\end{bmatrix}
\begin{bmatrix}
X_{ab}\\
1
\end{bmatrix}
$$

$$
d_a>0,\qquad d_b>0
$$

**Reprojection Error**

$$
\begin{bmatrix}
x'\\
y'\\
z'
\end{bmatrix}
=
P_n
\begin{bmatrix}
X_{ab}\\
1
\end{bmatrix}
$$

$$
e_n =
\left\|
\bar{x}_n-
\begin{bmatrix}
x'/z'\\
y'/z'
\end{bmatrix}
\right\|_2
$$

재투영 오차가 임계값 이하이고 깊이가 양수인 관측점을
Inlier로 판단한다.
### 3.4. Bundle Adjustment

**Problem.** 부정확한 Camera Pose는 잘못된 3D Point를 생성하고, 잘못된 3D Point는 다시 카메라 Pose 추정에 영향을 준다. 이러한 과정이 반복되면 오차가 누적되고 일부 특징점은 복원되지 못할 수 있다.

**Method.**

- **Local BA** — 새로운 이미지를 등록할 때 관련성이 높은 카메라와 3D Point를 중심으로 최적화한다.
- **Global BA** — 복원 모델이 일정 비율 이상 성장하면 전체 모델을 최적화한다.
- **Robust Loss** — Local BA에서 Cauchy Loss를 사용하여 큰 오차를 가진 관측점의 영향력을 줄인다.
- **Filtering** — 재투영 오차가 큰 관측점과 기하학적으로 불안정한 3D Point를 제거한다.
- **Re-triangulation** — 개선된 카메라 Pose를 이용해 기존에 복원하지 못했던 특징점을 다시 삼각측량한다.

특히 BA, Filtering, Re-triangulation을 반복하는 개선 전략은 누적 오차를 줄이고 복원의 완성도를 높이는 데 기여한다.

**Bundle Adjustment Objective Function**

$$
\min_{P,X}
\sum_{(i,j)\in\mathcal{O}}
\rho\left(
\|x_{ij}-\pi(P_i,X_j)\|_2^2
\right)
$$

- $P_i$ — 카메라 파라미터
- $X_j$ — 3D Point
- $x_{ij}$ — 실제 관측된 2D 특징점
- $\pi$ — 카메라 투영 함수
- $\rho$ — Robust Loss Function
- $\mathcal{O}$ — 관측 관계의 집합

**Cauchy Loss Function**

$$
\rho(s)=c^2\log\left(1+\frac{s}{c^2}\right)
$$

**Derivative of Cauchy Loss**

$$
\rho'(s)=\frac{1}{1+s/c^2}
$$

오차가 커질수록 미분값이 감소하므로
Outlier가 최적화 과정에 미치는 영향력이 줄어든다.

### 3.5. Redundant View Mining

**Problem.** 대규모 이미지 데이터셋에서는 비슷한 위치와 방향에서 촬영된 이미지가 많아지며, 모든 카메라의 Pose를 개별적으로 최적화하는 BA의 계산 비용이 증가한다.

**Method.** 공통으로 관측하는 3D Point의 비율을 이용하여 이미 복원된 영역의 중복도가 높은 카메라들을 그룹화한다. 그룹 내부 카메라들의 상대적인 Pose는 고정하고 그룹 전체의 Pose를 최적화한다. 최근에 등록되었거나 오차가 큰 카메라는 독립적으로 최적화한다.

이를 통해 최적화 변수의 수를 줄이고 복원 품질과 연산 비용 사이의 균형을 유지한다.

## 4. Conclusion

| Contribution | 주요 개선 효과 |
| --- | --- |
| Scene Graph Augmentation | 초기 복원 및 삼각측량의 안정성 |
| Next Best View Selection | 카메라 Pose 추정 정확도 |
| Robust and Efficient Triangulation | 3D 구조의 복원 완성도 |
| Bundle Adjustment | 누적 오차 감소 및 복원 개선 |
| Redundant View Mining | 대규모 최적화의 계산 효율 |

본 논문은 Incremental SfM의 여러 단계를 개선하여 기존 시스템보다 강건하고 완전한 3D 복원을 가능하게 했으며, 전체 시스템을 COLMAP으로 공개하였다.

COLMAP은 이후 3D Gaussian Splatting과 같은 3D Reconstruction 연구에서도 카메라 파라미터와 초기 Sparse Point Cloud를 얻기 위해 활용되는 중요한 기반 기술이다.
