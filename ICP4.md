                                   Welcome to the Python/Deep Learning Assignment!

# Data Analysis and Machine Learning
### 1. [Data Analysis](#Data-Analysis)
 1.1 [Load the Data](#Load-the-Data)

 1.2 [Manipulating the Data](#Manipulating-the-Data)

 1.3 [Visualizing the Data](#Visualizing-the-Data)
### 2. [Machine Learning](#Machine-Learning)
 2.1 [Train the Model](#Train-the-model)

 2.2 [Test Predictions](#Test-Predictions)

## Data Analysis
>### **Load the Data**

Import the required packages and load the data using pandas data frame

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_1.jpg)

>### **Manipulating the Data**

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_2.jpg)

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_3.jpg)

>## **Visualizing the Data**

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_4.jpg)

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/output_10_1.png)

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_5.jpg)

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/output_11_1.png)

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_6.jpg)

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/output_12_1.png)

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_7.jpg)

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/output_13_1.png)

## Machine Learning

>### **Split the Data for Validation**

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_8.jpg)

>### **Train-the-Model**

In this we are using Naive Bayes algorithm for training the iris dataset using scikit-learn library.
Naive Bayes methods are a set of supervised learning algorithms based on applying Bayes’ theorem with the “naive” assumption of conditional independence between every pair of features given the value of the class variable.

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_9.jpg)

>### **Output**
![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_10.jpg)

>### **Test Predictions**

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_11.jpg)

>### **Train the Model**

Another model we used to train the data is SVM.
SVM is a supervised machine learning algorithm which can be used for classification or regression problems. It uses a technique called the kernel trick to transform your data and then based on these transformations it finds an optimal boundary between the possible outputs.

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_12.jpg)

>### **Output**

![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_13.jpg)

>### **Test Predictions**
![](https://github.com/Nagu34/CSEE5590_Python_DL/blob/master/ICP4/Documentation/m_14.jpg)

>### **Comparing the Both Results**

For Naive Bayes algorithm. The model was very accurate at classifying setosa and versicolor (True Positive/All = 1.0). However, accuracy for virginica was lower (9/10 = 0.9).

For LinearSVM algorithm. The model was very accurate at classifying setosa and virginica (True Positive/All = 1.0). However, accuracy for versicolor was lower (19/20 = 0.95).
