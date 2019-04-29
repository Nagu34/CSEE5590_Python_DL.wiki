## Deep Learning Lab Assignment 3

> **Authors**

***

LAB ID-1

1.Nagababu Chilukuri, Class Id-26

2.Nikita Goyal, Class Id-7

3.Ronnie Dean Antwiler II, Class Id-1

 > ### Introduction

***

This lab Assignment includes Linear Regression,Logistic Regression using keras and also text and image classification using CNN and LSTM neural networks. We have used Tensorboard to view the graphs of loss and accuracy. 

The Datasets we have used:

1)
2) Heart Disease UCI
3) 10 Monkey Species
4) Movies Reviews

> ### Objective 
***
The main objective of this lab Assignment is to get familiar with the Keras library.  To understand that, we have used the following concepts
1) Recurrent neural network variant LSTM
2) Image classification using CNN
3) Linear regression
4) Logistic regression

> ### Workflow
***
**Question-1**

 Build a Sequential model using keras to implement Linear Regression with any data set of your choice except the datasets being discussed in the class or used before

a. Show the graph on TensorBoard

b. Plot the loss and then change the below parameter and report your view how the result changes in each case:

      a.learning rate
      b.batch size
      c.optimizer
      d.activation function
**Solution 1:**
> Loading the Tensorboard Extension
***


![Captureq3 1](https://user-images.githubusercontent.com/47010164/56871729-4bb49b00-69e7-11e9-936d-601e9d3d7893.PNG)
> Loading the Data and Analyzing 
***

![captureq3 2](https://user-images.githubusercontent.com/47010164/56871731-4ce5c800-69e7-11e9-9e6a-4c5697ad118a.PNG)
![Captureq3 3](https://user-images.githubusercontent.com/47010164/56871734-4f482200-69e7-11e9-80e1-93f67448fddf.PNG)
> Split the Dataset into train and test set
***

![Captureq3 4](https://user-images.githubusercontent.com/47010164/56871742-5b33e400-69e7-11e9-9cf2-1fbcddfbc92c.PNG)
![Captureq3 5](https://user-images.githubusercontent.com/47010164/56871744-5d963e00-69e7-11e9-9407-16eef35c11b4.PNG)
![Captureq3 6](https://user-images.githubusercontent.com/47010164/56871745-60912e80-69e7-11e9-8910-80351757ce6f.PNG)
![Captureq3 7](https://user-images.githubusercontent.com/47010164/56871746-625af200-69e7-11e9-93c8-745d03ba0045.PNG)
> Build the model
***

![Capture3 8](https://user-images.githubusercontent.com/47010164/56871750-69820000-69e7-11e9-8cbb-52a15098ce44.PNG)
> Running 1000 echos
***
![Capture3 9](https://user-images.githubusercontent.com/47010164/56871751-6be45a00-69e7-11e9-8f52-6536d000d8b6.PNG)
![Capture3 10](https://user-images.githubusercontent.com/47010164/56871752-6dae1d80-69e7-11e9-83c2-adc8a8e4c243.PNG)
![Captureq3 11](https://user-images.githubusercontent.com/47010164/56872015-f4fc9080-69e9-11e9-844d-7373337e38d1.PNG)
![Captureq3 12](https://user-images.githubusercontent.com/47010164/56872017-f7f78100-69e9-11e9-8572-f1862eae91ca.PNG)
![Captureq3 13](https://user-images.githubusercontent.com/47010164/56872018-f928ae00-69e9-11e9-8d7e-8bc1ec3b9046.PNG)
![Captureq3 14](https://user-images.githubusercontent.com/47010164/56872020-fb8b0800-69e9-11e9-9c6b-375f647953c2.PNG)
![Captureq3 15](https://user-images.githubusercontent.com/47010164/56872022-fcbc3500-69e9-11e9-849e-cf71905320a9.PNG)
> Plotting the Data
***

![Captureq3 16](https://user-images.githubusercontent.com/47010164/56872023-ffb72580-69e9-11e9-8d0b-9704ed1ffda1.PNG)
![Capture3 17](https://user-images.githubusercontent.com/47010164/56872024-05147000-69ea-11e9-8fd3-ad03b37ba68a.PNG)
![Captureq3 18](https://user-images.githubusercontent.com/47010164/56872026-080f6080-69ea-11e9-91cf-cfda1288a49d.PNG)
![Captureq3 19](https://user-images.githubusercontent.com/47010164/56872028-0a71ba80-69ea-11e9-99d2-71abe6d7aa7c.PNG)
![Captureq3 20](https://user-images.githubusercontent.com/47010164/56872033-0e054180-69ea-11e9-812d-4b08b04959ba.PNG)


