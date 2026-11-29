## Flow:

1. Create superposition of all possible values of x
2. Calculate f(x) for each of those x using qubo basis encoder circuit </br>
`State = normalization_constant summation {|f(x)> |x>}`
3. Use grover adaptive search
--> Select a random current candidate </br>
--> Oracle marks all those f(x) which are less than the current candidate </br>
`State = normalization_constant summation {- |(f(x)<T)> |x> + |(f(x)>=T)> |x>}` </br>
--> Diffuser amplifies the good candidates </br>
--> New candidate = one of the better candidates </br>
Iterate a few times to get the best optimal value of the function f(x)