
d_fine = 1024;
max_levels = 9;

model = struct;
model.xh = cell(max_levels,1);
model.Ah = cell(max_levels,1);
model.bh = cell(max_levels,1);
model.h = cell(max_levels,1);
model.n = cell(max_levels,1);
model.Rh = cell(max_levels-1,1);
model.Ph = cell(max_levels-1,1);
model.fh = cell(max_levels,1);

for k = 1:max_levels
  d = d_fine*1/2^(k-1);
  n = d*d;
  model.h{k} = 1/(n+1);
  model.n{k} = n;
  model.Ah{k} = delsq(numgrid('S',d+2));
  
  [xx,yy] = unit_mesh(d,d);
  nb = nemo_b(xx,yy);
  model.bh{k} = nb(:);
  assert(length(model.bh{k}) == n);
end

%%
function [X, Y] = unit_mesh(nx, ny)
    lx = linspace(0, 1, nx);
    ly = linspace(0, 1, ny);
    [X, Y] = meshgrid(lx, ly);
end

function y = myexp(x)
  y = exp(clip(x,-50,50));
end

function S = spdiag(d)
  n = length(d);
  S = spdiags(d,0,n,n);
end

function b = nemo_b(x, y)
  b = (9*pi^2 + myexp((x.^2 - x.^3).*sin(3.*pi.*y)) .* (x.^2 - x.^3) ...
    + 6.*x - 2) .* sin(3.*pi.*x);
end

function [f, g] = nemo_obj(x, A, b, h)
  cx = sum(x.^2.*myexp(x) - myexp(x));
  f  = 0.5 * dot(x,A*x) + h*10*cx - dot(x,b);

  if( nargout > 1 )
    Dcx = myexp(x).*(x.^2 + 2*x - 1);
    g = 0.5 .* (A + A') * x + h*10*Dcx - b;
  end
end

function [H] = nemo_hess(x, A, h)
    D2cx = myexp(x).*(x.^2 + 4*x + 1);
    H = 0.5 .* (A + A') + h*10*spdiag(D2cx);
end

function [y] = nemo_ihess_p(x, A, h, rhs)
  % XXX: use matrix-free formulation for large dimensions
  y = nemo_hess(x,A,h) \ rhs;
end

for k = 1:max_levels
  model.fh{k} = @(x) nemo_obj(x,model.Ah{k},model.bh{k},model.h{k});
end
