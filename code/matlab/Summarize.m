%  File:     Summarize.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
function Summarize(filename,plotter,times,steps,corr,label)
  assert(length(steps) == length(times));
  fileID = fopen(filename,'W');
  maxit = length(times);
  fprintf(fileID,'label,k,fk,gk_norm,xk_fre,alpha,coarse,time_elapsed\n');
  
  for k = 1:maxit
    fprintf(fileID,'%s,%d,%e,%e,%e,%f,%d,%f\n',label,k, ...
      plotter.FuncValue(k),plotter.GradNorm(k),plotter.RecError(k),steps(k),corr(k),times(k));
  end
  fclose(fileID);
end