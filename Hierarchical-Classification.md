In this page we describe some special instances of hierarchical classification
models and how to train them with the utilities provided by Marvin. We take the
viewpoint of [1] and regard hierarchical classification as a purely supervised
learning problem. Therefore, we make the assumption that the hierarchy of
classes is known *a-priori*, although the algorithms described work equally well
for hierarchies built on the fly. That's because the scikit-learn estimator that
we introduce here expects a pre-defined class hierarchy as a parameter. How this
hierarchy is determined is then not in the scope of what is presented on this
page.

Even though many methods in the literature deal with the case when the
hierarchical structure is a DAG, here we restrict to the rooted tree case only.


## Types of Hierarchical Classification

Many types of hierarchical classification approaches have been proposed, most of
which are surveyed in [1]. For example, the **local classifier** approach
consists of assigning a classifier to a subset of all the classes in the
hierarchy tree. For example, the "local classifier per node" approach, which is
perhaps the most popular one, assigns a binary classification model to each
node, with the exception of the root node. On the other hand, the "local
classifier per parent node" assigns a multi-class classifier to each parent
node, that is including the root node, but excluding all the leaves. Local
hierarchical classifiers for scikit-learn are implemented in
[sklearn-hierarchical-classification](https://github.com/globality-corp/sklearn-hierarchical-classification).

Another local method that appears to be less used is the so-called "local
classifier per level". A local classifier is assigned to each level of the class
hierarchy and the results are then combined.

Currently, Marvin provides two types of hierarchical classification models from
the ones mentioned above: the "local classifier per parent node" and the "local
classifier per level".

Before moving on to the next section, we mention that, besides the local
approaches, there is a *global* one whereby a single model is trained that takes
into account the hierarchical structure of classes. An example of such an
approach can be found in [2], where the hierarchical problem is turned into a
multi-label problem, with some post-processing that ensures consistency of the
prediction with the hierarchical structure of the original problem.

## Local Classifier per Parent Node

The model implemented by Marvin relies on the following assumptions. The
hierarchy of classes is expected to be a rooted tree. Therefore, no cycles
should exist in the graph declaration that represents the hierarchy.
Furthermore, it is assumed that one is interested in classifying down to the
leaves of the hierarchy. rather than stopping at an internal node from the tree.

By construction, we can regard the probability distribution of each local
classifier in the hierarchical model as providing the probabilities of classes
*given* their common parent node. Therefore, the probability distribution we are
after is given by the recursive relation

<img src="https://render.githubusercontent.com/render/math?math=p(c) =
p(c|\pi_c)p(\pi_c)"/>

where <img src="https://render.githubusercontent.com/render/math?math=\pi_c"/>
denotes the parent of the class *c*. This expression is indeed recursive, since
we can give a similar expression for <img
src="https://render.githubusercontent.com/render/math?math=p(\pi_c)"/>, up to
the point where <img
src="https://render.githubusercontent.com/render/math?math=\pi_c"/> is the root
of the tree, and the corresponding probability is *1*. Knowing the path from the
node *c* up to the root, we see that the probability is just the product of the
conditional probabilities on each node along it. Obviously, <img
src="https://render.githubusercontent.com/render/math?math=p(c|d) = 0"/> if *d*
is not the parent of *c*.

A simple way to describe a rooted tree is to list its nodes in a dictionary and
assign the list of their children to them. The root node can be inferred by
removing the set all the nodes that are children of other nodes from the set of
all parent (i.e. internal) nodes.

## Local Classifiers per Level

The hierarchical classification problem for rooted trees in which leaf nodes
have equal depth can also be approached on a level (or layer) basis. When there
are mode classes than levels, this approach yields, in general, a simpler model
when compared to the other local approaches. This is perhaps one of the main
reasons why this solution is not widely applied, apart from baselining and
testing. Nonetheless, this approach can still provide improvements over flat
classification and prove effective when training on low spec machines.

### Formal Definition of the Problem

We now formalise our notion of *hierarchy* and *layers*. Recall that we are
restricting our attention to rooted trees where all the leaf nodes have the same
depth. All the nodes with the same depth form a *layer*. A possible way of
describing a hierarchy with <img
src="https://render.githubusercontent.com/render/math?math=n"/> layers is with a
set of <img src="https://render.githubusercontent.com/render/math?math=n-1"/>
maps. If <img
src="https://render.githubusercontent.com/render/math?math=\chi_i"/> denotes the
set of nodes in the <img
src="https://render.githubusercontent.com/render/math?math=i"/>th layer, then
the maps

<img src="https://render.githubusercontent.com/render/math?math=\mu_i:\chi_{i %2B 1}\to\chi_i"/>

relate the nodes from a layer to the one above. We then require these maps to satisfy

<img src="https://render.githubusercontent.com/render/math?math=\dom\mu_i = \ran\mu_{i %2B 1}"/>

We also define <img
src="https://render.githubusercontent.com/render/math?math=\mu_n"/> to be the
identity map over <img
src="https://render.githubusercontent.com/render/math?math=\chi_n"/>, which is
the set of all the leaves of the hierarchy tree. In practical terms, it is
convenient to compute the maps <img
src="https://render.githubusercontent.com/render/math?math=\mu^*_i:\chi_n\to\chi_i"/>
by composition, viz.

<img src="https://render.githubusercontent.com/render/math?math=\mu^*_i = \mu_i\circ\cdots\circ\mu_{n-1}"/>

These can be used to generate the data that is to be used to train a
classification model <img
src="https://render.githubusercontent.com/render/math?math=h_i"/> on each of the
layers of the hierarchy, starting from the training data with labels from <img
src="https://render.githubusercontent.com/render/math?math=\chi_n"/>.

Once these models have been trained, the hierarchical model <img
src="https://render.githubusercontent.com/render/math?math=h"/> is computed via

<img
src="https://render.githubusercontent.com/render/math?math=h(f)(c)=\frac{\displaystyle\prod_{k=1}^nh_k(f)(\mu^*_k(c))}{\displaystyle\sum_{c'\in\chi_n}\prod_{k=1}^nh_k(f)(\mu^*_k(c'))}"
/>

where <img src="https://render.githubusercontent.com/render/math?math=f"/> is
any feature to be predicted.

## Model Evaluation

Metrics for hierarchical models that generalise the notions of (micro)
precision, recall and F-score are surveyed in [1]. Within the setting described
in this page, we can give a notion of accuracy which is along these lines and
that naturally generalises the ordinary notion of precision. Note that this
coincides with all the other micro metrics already mentioned, as with the
ordinary, non-hierarchical, case.

Such a metric is defined as follows: for each prediction, we replace the
predicted class with their path up to the root (not included). We do the same
with the ground truth and we then compare how many classes along the path for
each prediction match and average it all out.

By definition, this hierarchical generalisation of the accuracy yields a value
that is at least as large as the ordinary accuracy.

## Example

The following example shows how to use the `LayeredHierarchicalClassifier`
estimator from `marvin`. The digit classification dataset is used as an example,
with a 3-layer hierarchy that is trying to model the digit details in terms of
shape just for illustration purposes.

~~~ python
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from marvin.hierarchical import LayeredHierarchicalClassifier


if __name__ == "__main__":
    data, targets = load_digits(return_X_y=True)

    X_train, X_test, y_train, y_test = train_test_split(
        data, targets, test_size=0.2, random_state=42
    )

    hierarchy = [
        {"r": "a", "s": "b", "m": "b"},
        {
            0: "r",
            3: "r",
            6: "r",
            8: "r",
            9: "r",
            1: "s",
            4: "s",
            7: "s",
            2: "m",
            5: "m",
        },
    ]

    layers = [
        ("l0", SVC(gamma=0.01, probability=True)),
        ("shape", LR(solver="lbfgs", multi_class="multinomial", max_iter=5000,),),
        ("digit", SVC(gamma=0.001, probability=True)),
    ]

    model = LayeredHierarchicalClassifier(layers, hierarchy)
    model.fit(X_train, y_train)

    # Estimate the ordinary and hierarchical accuracies
    print(f"Ordinary accuracy     : {model.score(X_test, y_test)}")
    print(f"Hierarchical accuracy : {model.h_score(X_test, y_test)}")
~~~

# References

[1]: Silla, C. N. et al., "A survey of hierarchical classification across
different application domains.", 2011.

[2]: Kiritchenko, S. "Hierarchical Text Categorization: Algorithms, Evaluation,
and Applications". Ph.D. Thesis, University of Ottawa, 2006
