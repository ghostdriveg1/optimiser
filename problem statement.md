AZeotropy 26: OPTIMISER

Motivation

As engineers, we always try to model the manufacturing processes in a way that optimizes the output. We often have limited knowledge about the underlying process mechanisms (process know-how), the exact functional form of the response, and the design variables. Therefore, we perform experiments or simulate the process to gain insights. However, experiments are sometimes tedious and expensive. One way to alleviate this burden is to build an approximate model known as the surrogate model (e.g., Response Surface Method (RSM), meta-models, and emulators). This approach is also known as black-box modeling.

Aim

The objective of this competition is to optimize one response variable while simultaneously satisfying specifications on other response variables. Participants must leverage mathematical and statistical models to analyze a limited number of data points and achieve the desired optimum output.

Competition Details

You will work on the layout of a process plant. A good plant layout must achieve cost minimization, maximize safety (minimize risk), and satisfy other practical constraints.

Variables & Constraints

T: Total cost function (exact functional form unknown).

C: Measure of cost. Range: $[275, 331]$

R: Measure of risk. Range: $[59, 76]$

Objective: Minimize $T$ over the specified ranges of $C$ and $R$.

Limit: Maximum of 20 query data points.

Structure of Competition

Optimization Problem

Participants will be provided with the Optimiser Simulator App.

Teams input values of $C$ and $R$ to obtain $T$.

Simulator link and instructions shared via email/WhatsApp by 27th February.

Submission Requirements

One combined submission consisting of:

Final Report (PDF)

Code / Notebook File (Python, MATLAB, R, Excel, etc.)

Report Guidelines

Must include:

Team Details: ID, names, contact info.

Experimental Data: Table of all queried $C$, $R$, and $T$ values.

Methodology: Strategy for data selection and handling noise.

Modelling & Analysis: Surrogate model used, equations, plots, and optimization method.

Final Results: Predicted optimal $C$, $R$, and minimum $T$.

Evaluation Criteria

Category

Marks

Description

A. Data Strategy

30

Intelligent selection of data points; efficiency in exploration.

B. Technical Analysis

45

Quality of modeling and mathematical rigor.

C. Accuracy

20

Proximity to the true global minimum (see scale below).

D. Report Quality

5

Clarity, organization, and presentation.

Accuracy Scoring (Category C):

Within 1%: 20 marks

Within 3%: 15 marks

Within 5%: 10 marks

Within 10%: 5 marks

Query Efficiency Bonus:

Teams receive a bonus of $(20 - X) \times 1$ marks, where $X$ is the number of simulator runs used.

Maximum Bonus: 10 marks (achieved by using 10 or fewer runs).

Certificates and Prizes

Top 5 Teams: Cash prizes totaling INR 15k.

Top 10 Teams: Certificate of Appreciation.

All Valid Submissions: Certificate of Participation.

Team Specifications

Max 2 participants per team.

Open to UG and PG students.

Cross-institution teams allowed.

Requirement: At least one member must be from a Chemical Engineering background.

Important Dates

Registration Deadline: 27th February

Final Submission: 4th March

Contact Information

Rohit Parmar Competitions Head, AZeotropy'26

Phone: +91 9301811308

Email: rohitparmar.azeotropy@gmail.com