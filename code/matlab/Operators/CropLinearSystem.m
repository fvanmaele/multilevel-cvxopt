%  File:     CropLinearSystem.m
%  Author:   Jan Plier, University of Heidelberg
function [C,d,cols,rows] = CropLinearSystem(A,b)

  assert( min(b) >= 0 );
  assert( all(~isnan(b)) );
  
  m = size(A,1);
  n = size(A,2);
  
  assert( m == length(b) );
  
  rows = find( b < 1e-9 )';
  cols = find( sum(A(rows,:)) )'; 
  
  rows = setdiff(1:m,rows);
  cols = setdiff(1:n,cols);
  
  C = A(:,cols);  
  idx = find(sum(C,2) == 0);
  rows = setdiff(rows,idx);
  
  C = A(rows,cols);
  d = b(rows);
  
  assert( all(sum(C,2) > 0) );
end

