# What is a Softmax Regression?

Softmax Regression is a multinomial version of Logistic Regression (**not** a regression algorithm).

## How does Softmax Regression work?

Softmax Regression works in the same way as Logistic Regression, except it uses a softmax function instead of a sigmoid, and can classify more than two classes.

## Important thing to note:

Softmax Regression needs some data proccessing in order to be effective. It requires you to convert the classes into numbers (this implementation uses one-hot encoding), and to scale the data for the best results (this implementation uses normal scaling).

## Experiment:

I initially used all of the features, but when I graphed the features, I noticed that "SepalWidthCm" had a lot of overlap between the classes. When I removed that feature, I noticed it improved accuracy from 90% to 93.33%. I wondered why this worked, and realized that this was called an irrelevant feature. Irrelevant features don't help the model make predictions, and add noise. It is best to remove these features.