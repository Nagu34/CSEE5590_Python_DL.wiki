# Python Lab_Assignment-1
>**Authors**
### **Lab Id-1**
1.Nagababu Chilukuri, Class Id-26

2.Nikita Goyal, Class Id-7

3.Ronnie Dean Antwiler II, Class Id-1
 
>### **Introduction:**
A lab Assignment was completed by using the concepts and logics taught in the class like Classes,sets,tuples,dictionary and many more.

>### **Objective:**
The main Objective is to understand and learn the following concepts of Python Programming:
1) Sets, Tuples, dictionary
2) lists,classes,objects,inheritance
3) Beautiful Soup

>###  Workflow:
**Question-1:**
Write a program that computes the net amount of a bank account based a transaction log from console input. The transaction log format is shown as following:
Suppose the following input is supplied to the program:
Deposit 300 
Deposit 250 
Withdraw 100 
Deposit 50 
Then the output should be Total amount -$500

**Solution-1**
>## Implementation

The string input transation is taken from console then pass it to the function. The  function calculates whether to increment the net amount when Deposit input is given, otherwise decrement the net amount when Wirthdraw input is given.

>Code Snippet:- 

![python_1](https://user-images.githubusercontent.com/15259752/52606613-df3eec80-2e38-11e9-8dd7-f32eb9e3411c.png)
>Input and Output:-

Enter input Transaction either Deposit or Withdraw.

> **Exapmle Input:-**

Deposit 100

Withdraw 50

![python_1_output](https://user-images.githubusercontent.com/15259752/52606641-f4b41680-2e38-11e9-80a0-94617433113a.png)

**Question-2:**
Suppose you have a list of tuples as follows:
[( ‘John’, (‘Physics’, 80)) , (‘ Daniel’, (‘Science’, 90)), (‘John’, (‘Science’, 95)), (‘Mark’,(‘Maths’, 100)), (‘Daniel’, (’History’, 75)), (‘Mark’, (‘Social’, 95))]
Create a dictionary with keys as names and values as list of (subjects, marks) in sorted order.
{John : [(‘Physics’, 80), (‘Science’, 95)]Daniel : [ (’History’, 75), (‘Science’, 90)]Mark : [ (‘Maths’, 100), (‘Social’, 95)]}

**Solution-2:**

> **Implementation:-**

Inorder to get list of tuples into dictionary, first initialize the tuple list and convert into sorted order with subjects and marks tuple and then convert it into dictionary.

> **Code Snippet:**

![python_2_1](https://user-images.githubusercontent.com/15259752/52606670-0e555e00-2e39-11e9-8d87-56459c5d18cf.png)

> **Input and Output:**

![python_2_output](https://user-images.githubusercontent.com/15259752/52606675-16150280-2e39-11e9-9df4-712762361656.png)

**Question-3:**
Consider the following scenario. You have a list of students who are attending class "Python" and another list of students who are attending class "Web Application".
1)Find the list of students who are attending both the classes.
2)Also find the list of students who are not common in both the classes. Print the both lists. Consider accepting the input from the console for list of students that belong to class “Python” and class “Web Application”.

**Solution-3:**

> **Implementation**

The list of students who are attending the classes python and web can figured out by using sets(). To get the common students. In this, we take the input from the console which includes the list of python class students and web programming class students and then check both the lists and compare it to get the common students.

> **Code Snippet:**

![program_3_1](https://user-images.githubusercontent.com/15259752/52606683-1c0ae380-2e39-11e9-9a74-1b7ac3d4e32b.png)
![program_3_2](https://user-images.githubusercontent.com/15259752/52606696-20cf9780-2e39-11e9-8e15-c55f10a40bf8.png)

> **Input and Output**

![program_3_output](https://user-images.githubusercontent.com/15259752/52606706-29c06900-2e39-11e9-8ca3-a4b407e284ea.png)

**Question-4:** Given a string, find the longest substring without repeating characters along with the length.

Input: "pwwkew"
Output: wke,3

**Solution-4:**

> **Code Snippet:**

![python_4_1](https://user-images.githubusercontent.com/15259752/52606718-32b13a80-2e39-11e9-9794-f733795d837b.png)

> **Input and Output**

![python_4_output](https://user-images.githubusercontent.com/15259752/52606724-39d84880-2e39-11e9-9b4b-2bd48a1acf1d.png)

**Question-5:**

Write a python program to create any one of the following management systems.

1. Airline Booking Reservation System (e.g. classes Flight, Person, Employee, Passenger etc.)

2. Library Management System(eg: Student, Book, Faculty, Department etc.)

**Solution-5:**

Airline Booking Reservation System:

> **Code Snippet:**
![program_5_1](https://user-images.githubusercontent.com/15259752/52610297-339c9900-2e46-11e9-8dda-a58dd2a755c4.png)
![program_5_2](https://user-images.githubusercontent.com/15259752/52610300-36978980-2e46-11e9-8f72-fe63d86cee10.png)
![program_5_3](https://user-images.githubusercontent.com/15259752/52610302-38614d00-2e46-11e9-8d16-f976993afa31.png)

> **Input and Output:**

![program_5_output](https://user-images.githubusercontent.com/15259752/52610306-3a2b1080-2e46-11e9-9fdd-caee1f93381d.png)



**Question-6:**

Program a code which download a webpage contains a table using Request library, then parse the page using Beautiful soup library. You should save the information about the states and their capitals in a file. Input:https://en.wikipedia.org/wiki/List_of_states_and_territories_of_the_United_StatesSample 
Output:Save the table in this link into a file

**Solution-6:**

we extract list of cities and states in the file as output.

> ****Code Snippet:****

![python_6_1](https://user-images.githubusercontent.com/15259752/52606731-3f359300-2e39-11e9-9c39-d2ede7a15d82.png)

> **Input and Output**

![python_6_output](https://user-images.githubusercontent.com/15259752/52606737-43fa4700-2e39-11e9-8bbc-4a9fd534faa4.png)




