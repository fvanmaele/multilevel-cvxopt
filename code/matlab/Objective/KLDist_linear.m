% TODO: do not hardcode thresholded value
%  File:     KLDist_linear.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
function [f,g] = KLDist_linear(A,x,b) % x
  Ax = A * x;
  assert( all(b > 0) );
  assert( length(Ax) == length(b) );
  
  f = Ax.*mylog(mydiv(Ax,b)) + b - Ax;
  f = sum(f);
  
  if( nargout > 1 )
    g = A'*mylog(mydiv(Ax,b));
  end
end

function [z] = mydiv(x, y)
  assert(length(x) == length(y))
  tmp = ones(length(x),1);
  y_pos = y > 0;
  tmp(y_pos) = x(y_pos) ./ y(y_pos);
  z = tmp;
end

% TODO: do not evaluate exp on every iteration
function [z] = mylog(x)
  z = log(clip(x, exp(-50), exp(50)));
end
