This page describes a few metrics for evaluating classification models exported
by Marvin that, to the best of our knowledge, are not readily available from
other sources.

## Probabilistic Confusion Matrix

A standard tool for the evaluation of a classification model is the analysis of
its confusion matrix on a test sample. In order to construct it, only the
information on the predicted class is used. If a probability distribution over
the possible classes is available, most of the information contained in it is
generally thrown away. A *probabilistic* confusion matrix can help retain part
of this information and provide a better estimator for the goodness of a
classification model. Let <img
src="https://render.githubusercontent.com/render/math?math=C"/> denote the set
of all the classes, and let <img
src="https://render.githubusercontent.com/render/math?math=S"/> be a sample set
for which the true classes, as well as the prediction probabilities are known.
If we denote by <img
src="https://render.githubusercontent.com/render/math?math=T_c"/> the subset of
samples from <img
src="https://render.githubusercontent.com/render/math?math=S"/> for which the
true class is <img
src="https://render.githubusercontent.com/render/math?math=c"/>, we can then
define the **probabilistic confusion matrix** as

<img src="https://render.githubusercontent.com/render/math?math=P_{ij} =
\frac1{|T_i|}\displaystyle\sum_{s\in T_i} p_s(j)"/>

where <img src="https://render.githubusercontent.com/render/math?math=p_s(j)"/>
is the predicted probability that sample <img
src="https://render.githubusercontent.com/render/math?math=s \in S"/> is of
class <img src="https://render.githubusercontent.com/render/math?math=j \in
C"/>.

Each row of this matrix has a clear interpretation of the average prediction
probability distribution for the corresponding true class. A probabilistic
confusion matrix can be constructed with Marvin using
``marvin.metrics.probabilistic_confusion_matrix``.

## Purity of a (Probabilistic) Confusion Matrix

As in the case of an ordinary confusion matrix, we would want the probabilistic
variant to be as close as possible to an identity matrix. The
``marvin.metrics.cm_purity`` gives a measure of how close a (probabilistic)
confusion matrix is to the identity. It does so by evaluating the normalised
Euclidean distance between the two matrices and subtracting the result from 1.
Hence, the closer the value of `cm_purity` to 1 the better the classification
model.
