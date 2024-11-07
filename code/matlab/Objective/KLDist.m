%  File:     KLDist.m
%  Author:   Jan Plier, University of Heidelberg
function [f,g] = KLDist(x,y) % x

  assert( all(y > 0) );
  assert( length(x) == length(y) );
  
  if( any( x == 0 ) )
    idx = find( x >= 1e-9 );  
    f = x(idx).*log(x(idx)./y(idx)) + y(idx) - x(idx);
  else
    f = x.*log(x./y) + y - x;
  end
  f = sum(f);
  
  if( nargout > 1 )
    if( any(x == 0) ), x = max(1e-9,x); end
    g = log(x./y);
  end

end

