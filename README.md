# Evaluation ReRAM on Dense Neural Network

<img src="AttachmentsREADME/NN_3D.png" alt="NN_3D" width="300"/>


##### Compiled by *g++.exe (Rev3, Built by MSYS2 project) 14.2.0*: 
```bash
g++ -std=c++20 -I -fPIC -shared -o ReRAM.dll ReRAM.cpp
```

## Experimental data of potentiation and depression

Curves of analog resistive switching and the normalization:

<img src="AttachmentsREADME/Normalization.png" alt="Normalization" width="300"/>

<!-- 
\left(  \right)
\frac{}{}
_{}
^{}
\times

^{}_{}

\begin{array}{cl}
 &  \\
 &  \\
 & \\
\end{array}

\vdots

-->

Normalization of weights:

$$
W=\left( \frac{W_{max}-W_{min}}{G_{max}-G_{min}} \right)\left( G-G_{min} \right)+W_{min}
$$

## Layers

<img src="AttachmentsREADME/Layers.png" alt="Layers" width="300"/>

$B$ Batch
pixels $=784$
$i_n$ number of inputs of layer $n$
$o_m$ number of outputs of layer $m$

Full connected:

$$
X_{B \times 784}
$$
$$
\begin{array}{cl}
\text{Linear} &  \text{ReLU} \\
z^{0}_{o_0 \times B} & a^{1}_{o_1 \times B} \\
z^{2}_{o_2 \times B} & a^{3}_{o_3 \times B} \\
\vdots \\
z^{N-1}_{10 \times B} &  \\
\end{array}
$$
$$
Prob. = P^{N} = P_{10 \times B} \\
Loss = L_{1 \times B}
$$

Through the Learning:

$$
\begin{array}{cl}
W^{0}_{o_0 \times 784} & b^{0}_{o_0 \times 1} \\
W^{2}_{o_2 \times i_2} & b^{2}_{o_2 \times 1} \\
\vdots \\
W^{N-1}_{10 \times i_{N-1}} & b^{N-1}_{10 \times 1} \\
\end{array}
$$
Number of inputs and outputs
$$
\begin{array}{cl}
\text{Linear to ReLU} & \text{On ReLU} \\
i_1=o_0 & i_1=o_1 \\
i_3=o_2 & i_3=o_3 \\
\vdots & \vdots \\
i_{N-2}=o_{N-3} & i_{N-2}=o_{N-2} \\
\end{array}
$$

## Normalization of training, validation and training images

$mean$: Mean of pixels of the training images.
$std$: Standart deviation of the training images.

$$
X_{784} = \frac{X_{784}-mean}{std}
$$

## Init of weights (linear layers)

The initialization of ReRAMs through Potentiation.

<img src="AttachmentsREADME/W+_p+.png" alt="W+_p+" width="300"/>

Resolution near $W \simeq 0$ is

$$
\frac{dW}{dp}|_{W \simeq 0} = \frac{\Delta W}{\text{1 pulse}}|_{W \simeq 0} = \Delta W_0
$$

If $\Delta W_0 < \frac{1}{\sqrt{i/2}}$:
Kaming He init to avoid Vanish problem

$$
W_{o \times i}=randn_{o \times i}*\left( \frac{1}{\sqrt{i/2}} \right)
$$

where $randn$ have normal distribution

<img src="AttachmentsREADME/NormDistr.png" alt="NormDistr" width="150"/>

If $\Delta W_0 \ge \frac{1}{\sqrt{i/2}}$:

$$
W_{o \times i}=W(0 \text{pulses} \pm 1 \text{pulse})_{o \times i}
$$

Where $\pm 1 \text{pulse}$: Random

Init of $b$:

$$
b_{o \times 1} = \text{zeros}_{o \times 1}
$$

## Forward

Forward through linear layers:

$$
z^0_{o_0 \times B} = W^0_{o_0 \times 784}(X_{B \times 784})^T + (b^0 b^0 \cdots)_{o_0 \times B} \\
\vdots \\
z^l_{o \times B} = W^l_{o \times i} a_{i \times B}^{l-1} + (b^l b^l \cdots)_{o \times B}
$$

Where $l$ is the number of layer.

Forward through ReLU layers:

$$
a^l_{o \times B} = ReLU(z^{l-1}_{i \times B}) \text{ }, o = i
$$

Softmax and cross entropy through the last layer $z^{N-1}_{10 \times B}$.

Softmax:

$$
P_{10 \times B} = \frac{(e^{z^2})_{10 \times B}}{\left( \sum_{j}^{10} e^{z^2_{ji}} \right)_{1 \times B}} = \widehat{y}_{_{10 \times B}}
$$

Where $\sum_{j}^{10} e^{z^2_{ji}}$ is the sum over the columns of $(e^{z^2})_{10 \times B}$.

Cross entropy to calculate loss $L$ using prob. of each correct label of the Batch $P_{a}, P_{b}, \cdots$:

$$
e^{L}_{1 \times B} = \left( P_{a} P_{b} \cdots \right)_{1 \times B} \\
L_{1 \times B} = -Ln(e^{L})_{1 \times B}
$$

$$
cost = \frac{\sum_{i}^{B} L_{1i}}{B} 
$$

## Backward

Backward in the last linear layer:

$$
grad(z^{N-1}_{10 \times B}) = \left(\frac{\partial L}{\partial z^{N-1}}\right)_{10 \times B} = \widehat{y}_{10 \times B} - y_{10 \times B}
$$

Where $y_{10 \times B}$ is composed by one hot vectors of correct labels:

$$
y_{10 \times B} = 
\begin{pmatrix}
0 & 1 & 0 & \cdots \\
1 & 0 & 0 & \cdots \\
\vdots & \vdots & \vdots & \ddots  \\
0 & 0 & 1 &
\end{pmatrix}_{10 \times B}
$$

Backward on linear layers:

$$
grad(W^{l}_{o \times i}) = \left(\frac{\partial L}{\partial W^l}\right)_{o \times i} = \frac{\partial L}{\partial z^l} \frac{\partial z^l}{\partial W^l}
$$

$$
= \frac{\partial L}{\partial z^l_{o \times B}} (a^{l-1}_{i \times B})^T
$$

For each element of $W^L_{o \times i}$, the gradient respect to number of pulses $p$:

$$
\frac{\partial L}{\partial p} = \frac{\partial L}{\partial W} \frac{\partial W}{\partial p}
$$

Training of each ReRAM:

$$
p = p + \alpha \frac{\partial L}{\partial p}
$$

where $\alpha$ is the Learing rate of the potentiation or depression.

If $\frac{\partial L}{\partial W} < 0$, so $\Delta W > 0$

<img src="AttachmentsREADME/W+_p+.png" alt="W+_p+" width="300"/>

Using $\frac{\partial W}{\partial p_+}$ of *smooth version*

$$
\frac{\partial L}{\partial p_+} = \left| \frac{\partial L}{\partial W} \frac{\partial W}{\partial p_+} \right|
$$

So, the Training through the Potentiation is

$$
p_+ = p_+ + \alpha_+ \frac{\partial L}{\partial p_+}
$$

with $\alpha_+ \frac{\partial L}{\partial p_+}$ must be round to an integer and is a metric of the **cost of ReRAM Training**.

But, the Learning uses the *experimental version* (no smooth) $W(p_+)$. Thus, the Forward is more realistic.

If $\frac{\partial L}{\partial W} > 0$, so $\Delta W < 0$

<img src="AttachmentsREADME/W-_p-.png" alt="W-_p-" width="300"/>

Using $\frac{\partial W}{\partial p_-}$ of *smooth version*

$$
\frac{\partial L}{\partial p_-} = \left| \frac{\partial L}{\partial W} \frac{\partial W}{\partial p_-} \right|
$$

So, the Training through the Depression is

$$
p_- = p_- + \alpha_- \frac{\partial L}{\partial p_-}
$$

with $\alpha_- \frac{\partial L}{\partial p_-}$ must be round to an integer and is a metric of the **cost of ReRAM Training**.

But, the Learning uses the *experimental version* (no smooth) $W(p_-)$. Thus, the Forward is more realistic.

Backward through the bias:

$$
grad(b^l) = \left( \frac{\partial L}{\partial b^l} \right)_{o \times 1} = \frac{\partial z^l}{\partial b^l} \frac{\partial L}{\partial z^l} = I \frac{\partial L}{\partial z^l}
$$

$$
= \begin{pmatrix}
\sum_{j}^{B} \frac{\partial L}{\partial z^l_{1j}} \\
\vdots \\
\sum_{j}^{B} \frac{\partial L}{\partial z^l_{oj}} 
\end{pmatrix}_{o \times 1}
$$

Where $\sum_{j}^{B} \frac{\partial L}{\partial z^l_{oj}}$ is the sum over the rows of $z^{l}_{o \times B}$

So, the Training is:

$$
b^l_{o \times 1} = b^l_{o \times 1} - \alpha_b \left( \frac{\partial L}{\partial b^l} \right)_{o \times 1}
$$

where $\alpha_b$ is the Learing rate of the bias.

Remember: $z^l_{o \times B} = W^l_{o \times i} a_{i \times B}^{l-1} + (b^l b^l \cdots)_{o \times B}$, so:

$$
grad(a^{l-1}) = \frac{\partial z^l}{\partial a^{l-1}} \frac{\partial L}{\partial z^l}
$$

$$
\left( \frac{\partial L}{\partial a^{l-1}} \right)_{i \times B} = (W^l_{o \times i})^T \left( \frac{\partial L}{\partial z^{l}} \right)_{o \times B}
$$

Backward through the ReLU layers:

$$
grad(z^{l-1}_{i \times B}) = \left( \frac{\partial L}{\partial z^{l-1}} \right)_{i \times B} = \frac{\partial L}{\partial a^{l}} \frac{\partial a^l}{\partial z^{l-1}}
$$

<img src="AttachmentsREADME/ReLU_gradReLU.png" alt="ReLU_gradReLU" width="150"/>

On the ReLU layers, the number of inputs is equal of the outputs, i.e. $i=o$.

$$
\left( \frac{\partial L}{\partial z^{l-1}} \right)_{i \times B} = \left( \frac{\partial L}{\partial a^{l}_{ij}} \delta_{z^{l-1}_{ij}>0} \right)_{o \times B}
$$

Where $\delta_{z^{l-1}_{ij}>0}$ is the Heaviside step function 

$H(z^{l-1}_{ij})$ equals 1 when 

$z^{l-1}_{ij}>0$ and 0 in other case.

## Accuracy using validation data

After each epoch using validation data: 

&emsp;Forward → $z^{N-1}_{10 \times B}$

&emsp;&emsp;Softmax → $P_{10 \times B}$

Predictions using maximum value of each row:

$$
Pe_{1 \times B} = \left( P_{1_{max}} \cdots P_{B_{max}} \right)_{1 \times B}
$$

$$
Accuracy = \frac{\sum_{1}^{\text{num. Batches}} \sum_{1}^{B} \delta_{Pe_j y_j}}{\text{num. validation data}}
$$

where $\delta_{Pe_j y_j}$ is the Dirac delta equals 1 when $Pe_j = y_j$ and $y_{1 \times B}$ is composed by the labels of the validation data.

## Creation of sintetic potentiation and depression curve to probe the framework

### Creation of potentiation curve

<img src="AttachmentsREADME/G_p+.png" alt="G_p+" width="300"/>

$$
G = ap^3 + bp^2 + m_1 p + G_{min}
$$

$$
\frac{dG}{dp} = 3ap^2 + 2bp + m_1
$$

$$
m_2 = 3ap^2_{max} + 2bp_{max} + m_1
$$

$$
G_{max} = ap^3_{max} + bp^2_{max} + m_1 p_{max} + G_{min}
$$

$$
a = \frac{p_{max}(m_1 + m_2) - 2(G_{max}-G_{min})}{p^3_{max}}
$$

$$
b = \frac{m_2 - m_1 - 3ap^2_{max}}{2p_{max}}
$$

When $G(p)$ is lineal:

$$
m_1 = m_2 = \frac{G_{max} - G_{min}}{p_{max}}
$$

### Creation of depression curve

<img src="AttachmentsREADME/G_p-.png" alt="G_p-" width="300"/>

$$
G = ap^3 + bp^2 + m_1 p + G_{max}
$$

$$
m_2 = 3ap^2_{max} + 2bp_{max} + m_1
$$

$$
G_{min} = ap^3_{max} + bp^2_{max} + m_1 p_{max} + G_{max}
$$

$$
a = \frac{p_{max}(m_1 + m_2) - 2(G_{min}-G_{max})}{p^3_{max}}
$$

$$
b = \frac{m_2 - m_1 - 3ap^2_{max}}{2p_{max}}
$$

When $G(p)$ is lineal:

$$
m_1 = m_2 = \frac{G_{min} - G_{max}}{p_{max}}
$$

Emulation of experimental noise:

$$
G_{exp} = G + \text{Gaussian noise}
$$

Where Gaussian noise have mean $=0$ and $\sigma_{noise} > 0$.

<img src="AttachmentsREADME/G_noise.png" alt="G_noise" width="300"/>

One conductivity $G$ per pulse.





