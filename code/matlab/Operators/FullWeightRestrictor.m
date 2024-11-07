%  File:     FullWeightRestrictor.m
%  Author:   Jan Plier, University of Heidelberg
function [R,P] = FullWeightRestrictor( varargin )

ip = inputParser;

%addRequired(ip,'n',@(x) x >= 3 && round(log2(x+1)) == log2(x+1) ); 
addRequired(ip,'n',@(x) x >= 3 && round(log2(x)) == log2(x) );
addParameter(ip,'dim',2,@(x) x == 1 || x == 2);
addParameter(ip,'lvl',1,@(x) x >= 1 && round(x) == x );
addParameter(ip,'avg',1,@(x) x == 0 || x == 1 ); 
parse(ip,varargin{:});
par = ip.Results;

assert( 2^(par.lvl) < par.n );

k = 2^(par.lvl);
rws = 2^(log2(par.n+1)-par.lvl) - 1;
n = par.n;

if( par.dim == 2 )  
  
  if( par.lvl > 1 )
    [Rl,Pl] = FullWeightRestrictor(((n+1)/2)-1,'dim',2,'lvl',par.lvl - 1);
  else
    Rl = 1;
    Pl = 1;
  end
  rws = ((n+1)/2) - 1;
  
  stencil = [1 2 1;2 4 2;1 2 1];
  [i,j] = ndgrid(1:2:2*rws,1:2:2*rws);
  R = MOPfilter2(n,n,stencil,'zero',i(:),j(:));
  
  if( par.avg == 1 )
    R = (1/16)*R;
    P = 4*R'; 
  else
    R = (1/4)*R;
    P = (1/4)*R';
  end
  
  R = Rl*R;
  P = P*Pl;
else  
  stencil = [1:k-1 k fliplr(1:k-1)];
  
  [i,j] = ndgrid(1,1:k:rws*k);
  R = MOPfilter2(1,n,stencil,'zero',i(:),j(:));
  
  if( par.avg == 1 )
    R = (1/k^2)*R;
    P = k*R';
  else
    R = (1/k)*R;
    P = (1/k)*R';
  end
end




  
end

