restoredefaultpath

addpath(strcat(userpath,"/tfocs"))
addpath(strcat(userpath,"/matrixmarket"))
addpath(strcat(userpath,"/minFunc_2012/minFunc"))
addpath(strcat(userpath,"/minFunc_2012/minFunc/compiled"))

addpath('Operators/')
addpath('Objective/')
addpath('CVX/')
addpath(genpath('Algorithms/'))

%% Discretization on fine and coarse levels
threshold = 1e-9;
max_levels = 6;
%max_levels = 9;
max_iter = 100;
%image = im2double(imread('vessel.png'));
image = imbinarize(imread('../../data/bone.png'));
image = double(image);

%label = 'vessel';
label = 'bone';
%label = 'phantom';
d_fine = 1024;
% [rows, cols] = size(image);
% assert(rows == cols);
% d_fine = rows;

%% Tomography model
model = struct;
model.xh = cell(max_levels,1);
model.Ah = cell(max_levels,1);
model.bh = cell(max_levels,1);
model.Rh = cell(max_levels-1,1);
model.Ph = cell(max_levels-1,1);

for k = 1:max_levels
  fprintf('level: %d\n',k)
  e = 1/2^(k-1);
  num_proj = 100;

  if strcmp(label,'phantom')
    [model.xh{k}, model.Ah{k}, model.bh{k}] = GetTomoModel( ...
      'd',d_fine*e,'NumProj',num_proj);
  else
    image_e = imresize(image,e,'nearest');
    [model.xh{k}, model.Ah{k}, model.bh{k}] = GetTomoModel( ...
      'd',d_fine*e,'x',image_e(:),'NumProj',num_proj);
  end
  [model.mh{k}, model.nh{k}] = size(model.Ah{k});
  [model.Rh{k}, model.Ph{k}] = FullWeightRestrictor(d_fine*e, 'dim', 2);
  model.Ph_norm{k} = norm(model.Ph{k},Inf);  % same for all levels when P is defined by stencil
  model.Rh_norm{k} = norm(model.Rh{k},Inf);
end

%% Write out operators for external use
% for k = 1:max_levels-1
%   d = sqrt(size(Rh{k}));
%   Rname = sprintf('/Users/fvanmaele/source/mtx/R_%d_%d.mtx', d(1), d(2));
%   Pname = sprintf('/Users/fvanmaele/source/mtx/P_%d_%d.mtx', d(2), d(1));
%   mmwrite(Rname, Rh{k});
%   mmwrite(Pname, Ph{k});
% end

%% Export model
% for k = 1:max_levels
%   d = sqrt(length(model.lh{k}));
% 
%   mmwrite(sprintf('/Users/fvanmaele/source/mtx/tomo_x_%d_nproj_100.mtx',d), model.xh{k});
%   mmwrite(sprintf('/Users/fvanmaele/source/mtx/tomo_A_%d_nproj_100.mtx',d), model.Ah{k});
%   mmwrite(sprintf('/Users/fvanmaele/source/mtx/tomo_b_%d_nproj_100.mtx',d), model.bh{k});
% end
