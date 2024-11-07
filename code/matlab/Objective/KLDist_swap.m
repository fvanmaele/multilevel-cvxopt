%  File:     KLDist_swap.m
%  Author:   Jan Plier, University of Heidelberg
function [f,g] = KLDist_swap(x,y) % y

  assert( all(x > 0) );
  assert( length(x) == length(y) );
  
  if( any( y == 0 ) )
    idx = find( y > 1e-9 );  
    f = x(idx).*log(x(idx)./y(idx)) + y(idx) - x(idx);
  else
    f = x.*log(x./y) + y - x;
  end
  f = sum(f);
  
  if( nargout > 1 )
    if( any( y == 0 ) ), y = max(1e-9,y); end
    g = 1 - x./y;
  end

end

