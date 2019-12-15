# Hierarchical Classification

In this page we describe a special instance of hierarchical classification and how to implement it with the utilities provided by Marvin. We take the viewpoint of [1] and regard hierarchical classification as a purely supervised learning problem. Therefore, we make the assumption that the hierarchy of classes is known *a-priori*, although the algorithms described work equally well for hierarchies built on the fly. That's because the scikit-learn estimator that we introduce here expects a pre-defined class hierarchy as a parameter. How this hierarchy is determined is then not in the scope of what is presented on this page.

Even though many methods in the literature deal with the case when the hierarchical structure is a DAG, here we restrict to the rooted tree case only.


## Types of Hierarchical Classification

Many types of hierarchical classification approaches have been proposed, most of which are surveyed in [1]. For example, the **local classifier** approach consists of assigning a classifier to a subset of all the classes in the hierarchy tree. For example, the "local classifier per node" approach, which is perhaps the most popular one, assigns a binary classification model to each node, with the exception of the root node. On the other hand, the "local classifier per parent node" assigns a multi-class classifier to each parent node, that is including the root node, but excluding all the leaves. Local hierarchical classifiers for scikit-learn are implemented in [sklearn-hierarchical-classification](https://github.com/globality-corp/sklearn-hierarchical-classification).

Another local method that appears to be less used is the so-called "local classifier per level". A local classifier is assigned to each level of the class hierarchy and the results are then combined. A special instance of this approach is the subject of this page.

Before moving on to the next section, we mention that, besides the local approaches, there is a *global* one whereby a single model is trained that takes into account the hierarchical structure of classes. An example of such an approach can be found in [2], where the hierarchical problem is turned into a multi-label problem, with some post-processing that ensures consistency of the prediction with the hierarchical structure of the original problem.

## Local Classifiers per Level

The hierarchical classification problem

# References

[1]: Silla, C. N. et al., "A survey of hierarchical classification across different application domains.", 2011.

[2]: Kiritchenko, S. "Hierarchical Text Categorization: Algorithms, Evaluation, and Applications". Ph.D. Thesis, University of Ottawa, 2006