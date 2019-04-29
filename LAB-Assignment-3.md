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

1) Mpg(Miles per gallon) 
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
![q3 1](https://user-images.githubusercontent.com/47010164/56874938-0dc57000-6a03-11e9-8d93-3aadda0be15a.PNG)
![q3 2](https://user-images.githubusercontent.com/47010164/56874940-0e5e0680-6a03-11e9-9f35-b194ac5bbd59.PNG)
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
![Captureq3 21](https://user-images.githubusercontent.com/47010164/56872061-a7345800-69ea-11e9-98bd-9a18bc38b2b8.PNG)
![Captureq3 22](https://user-images.githubusercontent.com/47010164/56872066-aac7df00-69ea-11e9-877e-4e34121f0014.PNG)
![Captureq3 23](https://user-images.githubusercontent.com/47010164/56872069-ad2a3900-69ea-11e9-8290-edfa7081f3c2.PNG)
![Captureq3 24](https://user-images.githubusercontent.com/47010164/56872070-b0252980-69ea-11e9-85ad-1e535c8d508b.PNG)
![Captureq3 25](https://user-images.githubusercontent.com/47010164/56872073-b3201a00-69ea-11e9-8341-72e6c70c64fb.PNG)
![Captureq3 26](https://user-images.githubusercontent.com/47010164/56872075-b6b3a100-69ea-11e9-9e38-ba9dc1856918.PNG)
![Captureq3 27](https://user-images.githubusercontent.com/47010164/56872085-ba472800-69ea-11e9-9ab2-58536ca3e8e7.PNG)
![Captureq3 28](https://user-images.githubusercontent.com/47010164/56872092-c337f980-69ea-11e9-9522-b4ed01ec0421.PNG)

**Question-2**
Implement *Logistic Regression on following dataset

 https://www.kaggle.com/ronitf/heart-disease-uci.

a. Normalize the data before feeding it to the model

b. Show the Loss on TensorBoard

c. Change three hyperparameter and report how the accuracy changes

**Solution-2**
>  Importing the required libraries
***

![Captureq2 1](https://user-images.githubusercontent.com/47010164/56872630-05643980-69f1-11e9-8c60-8a5e359edc05.PNG)
> Importing the Database
***

![Captureq2 2](https://user-images.githubusercontent.com/47010164/56872631-06956680-69f1-11e9-8a7b-c05dd59e79d6.PNG)
![Captureq2 3](https://user-images.githubusercontent.com/47010164/56872632-09905700-69f1-11e9-8602-1b76b283f662.PNG)
> Analyzing the Database
***

![Captureq2 4](https://user-images.githubusercontent.com/47010164/56872633-0c8b4780-69f1-11e9-8684-6b1e85d8c7d9.PNG)
![Captureq2 5](https://user-images.githubusercontent.com/47010164/56872635-0e550b00-69f1-11e9-9027-3bb54f926fdb.PNG)
![Captureq2 6](https://user-images.githubusercontent.com/47010164/56872637-101ece80-69f1-11e9-8ed0-014cc71fa21d.PNG)
![Captureq2 7](https://user-images.githubusercontent.com/47010164/56872639-1319bf00-69f1-11e9-9e85-98750d3c754b.PNG)
![Captureq2 8](https://user-images.githubusercontent.com/47010164/56872640-1614af80-69f1-11e9-8bd8-86ffde3c264e.PNG)
> Splitting the database into train and test set
***

![Captureq2 9](https://user-images.githubusercontent.com/47010164/56872642-190fa000-69f1-11e9-8f0b-07c6556ba892.PNG)
![Captureq2 10](https://user-images.githubusercontent.com/47010164/56872644-1b71fa00-69f1-11e9-95e3-a9cc984501a4.PNG)
![Captureq2 11](https://user-images.githubusercontent.com/47010164/56872646-1f058100-69f1-11e9-92d1-359f252d2d2b.PNG)
> Visualizing the Graphs on Tensorboard
***

![Captureq2 16](https://user-images.githubusercontent.com/47010164/56873226-7ce89780-69f6-11e9-95f8-79ad1370de8e.PNG)
![Captureq2 17](https://user-images.githubusercontent.com/47010164/56873227-7e19c480-69f6-11e9-8920-d0d8b1923b9b.PNG)
![Captureq2 12](https://user-images.githubusercontent.com/47010164/56872648-22007180-69f1-11e9-8080-e0b17ebce9fe.PNG)
![Captureq2 13](https://user-images.githubusercontent.com/47010164/56872649-2593f880-69f1-11e9-84bf-93bb7533296e.PNG)

**Question-3**
Implement the image classification with CNN model on anyone of the following datasets 

https://www.kaggle.com/slothkong/10-monkey-species

https://www.kaggle.com/prasunroy/natural-images

**Solution-3:**

> Import the required libraries

***

![Captureq1 1](https://user-images.githubusercontent.com/47010164/56873367-8f170580-69f7-11e9-9e71-cc8e3988a9b9.PNG)
![Captureq1 2](https://user-images.githubusercontent.com/47010164/56873371-90483280-69f7-11e9-9d09-da55a9e24ac3.PNG)
![Captureq1 3](https://user-images.githubusercontent.com/47010164/56873372-92aa8c80-69f7-11e9-9585-d601523e08ff.PNG)
> Mapping the labels to Integers
***

![Captureq1 4](https://user-images.githubusercontent.com/47010164/56873373-950ce680-69f7-11e9-8539-33cd4391d57a.PNG)
![Captureq1 5](https://user-images.githubusercontent.com/47010164/56873376-96d6aa00-69f7-11e9-87b0-8b40e3497281.PNG)
![Captureq1 6](https://user-images.githubusercontent.com/47010164/56873380-99d19a80-69f7-11e9-9db3-7998b4d87838.PNG)
![Captureq1 7](https://user-images.githubusercontent.com/47010164/56873847-f1bdd080-69fa-11e9-9dac-fb3977018b9c.PNG)

![Captureq1 7](https://user-images.githubusercontent.com/47010164/56873387-9fc77b80-69f7-11e9-9352-35fcf860daca.PNG)
![Captureq1 8](https://user-images.githubusercontent.com/47010164/56873390-a2c26c00-69f7-11e9-9388-c8259d73acce.PNG)
![Captureq1 9](https://user-images.githubusercontent.com/47010164/56873393-a5bd5c80-69f7-11e9-879b-3ea6be858fde.PNG)
![Captureqq1 10](https://user-images.githubusercontent.com/47010164/56873395-abb33d80-69f7-11e9-9f33-899d9a64b17b.PNG)
![captureq1 11](https://user-images.githubusercontent.com/47010164/56873571-d2be3f00-69f8-11e9-8502-efa07cb02f9e.PNG)
![Captureq1 12](https://user-images.githubusercontent.com/47010164/56873576-d5b92f80-69f8-11e9-84d2-9f76485061da.PNG)
![Captureq1 13](https://user-images.githubusercontent.com/47010164/56873578-d782f300-69f8-11e9-838a-8c3a52426a37.PNG)
![Captureq1 14](https://user-images.githubusercontent.com/47010164/56873579-d9e54d00-69f8-11e9-9db5-fb5aa5fc6b14.PNG)

**Question-4:**
Implement the text classification with CNN model on the following movie reviews dataset 
  
https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews/data.

**Solution 4:**

![Captureq4 1](https://user-images.githubusercontent.com/47010164/56874277-8b3ab180-69fe-11e9-8803-aab6be47d4da.PNG)
![Captureq4 2](https://user-images.githubusercontent.com/47010164/56874279-8c6bde80-69fe-11e9-9324-41f25e63b352.PNG)
![Captureq4 3](https://user-images.githubusercontent.com/47010164/56874281-8d9d0b80-69fe-11e9-8a47-b211c0266a71.PNG)
![Captureq4 4](https://user-images.githubusercontent.com/47010164/56874283-8f66cf00-69fe-11e9-9c1d-bf2291f742e2.PNG)
![Captureq4 5](https://user-images.githubusercontent.com/47010164/56874285-91309280-69fe-11e9-8971-cdea159558f1.PNG)
![Captureq4 6](https://user-images.githubusercontent.com/47010164/56874288-9392ec80-69fe-11e9-9aba-2ef63d53086c.PNG)
![Captureq4 7](https://user-images.githubusercontent.com/47010164/56874290-955cb000-69fe-11e9-8bb1-be165eab22f1.PNG)
![Captureq4 8](https://user-images.githubusercontent.com/47010164/56874291-968ddd00-69fe-11e9-91bc-f19297676c0c.PNG)
![Captureq4 9](https://user-images.githubusercontent.com/47010164/56874293-9857a080-69fe-11e9-9799-6d6631c7792e.PNG)
![Captureq4 10](https://user-images.githubusercontent.com/47010164/56874294-9988cd80-69fe-11e9-87c1-4c8090a41c92.PNG)
![Captureq4 11](https://user-images.githubusercontent.com/47010164/56874297-9beb2780-69fe-11e9-9ebc-bfb7b595e768.PNG)
![Captureq4 12](https://user-images.githubusercontent.com/47010164/56874299-9e4d8180-69fe-11e9-8d9d-252b9c790fad.PNG)

**Question 5:**

Implement the text classification with LSTM model on the following movie reviews dataset

https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews/data

**Solution 5:**

![q5 1](https://user-images.githubusercontent.com/47010164/56874838-3f8a0700-6a02-11e9-8188-1239972a12ab.PNG)
![q5 2](https://user-images.githubusercontent.com/47010164/56874840-40bb3400-6a02-11e9-8768-0d2af16ccdae.PNG)
![q5 3](https://user-images.githubusercontent.com/47010164/56874842-41ec6100-6a02-11e9-9892-30f404d76459.PNG)
![q5 4](https://user-images.githubusercontent.com/47010164/56874844-431d8e00-6a02-11e9-9f88-8e7e6aa4dfa6.PNG)
![q5 5](https://user-images.githubusercontent.com/47010164/56874846-46b11500-6a02-11e9-9a89-4d8c35b2f2f1.PNG)
![q5 6](https://user-images.githubusercontent.com/47010164/56874848-487ad880-6a02-11e9-836d-e0274c02a5c5.PNG)
![q5 7](https://user-images.githubusercontent.com/47010164/56874849-49ac0580-6a02-11e9-9ab5-0ada874de8b8.PNG)
![q5 8](https://user-images.githubusercontent.com/47010164/56874850-4b75c900-6a02-11e9-995c-3adf1e23f2ce.PNG)
![q5 9](https://user-images.githubusercontent.com/47010164/56874852-4fa1e680-6a02-11e9-9508-887e139fc46d.PNG)

**Question 6:**

Compare the results of CNN and LSTM models, for the text classification and describe, which model is best for the text classification based on your results. Tune the hyperparameters to attain good accuracy and show the results.

