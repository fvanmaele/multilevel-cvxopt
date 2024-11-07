%  File:     PlotterBox.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
classdef PlotterBox
  %UNTITLED5 Summary of this class goes here
  %   Detailed explanation goes here

  properties
    RecError      % recovery error
    ProjGradNorm  % norm of gradient
    FuncValue     % objective value
    LowerBound {mustBeFloat}
    UpperBound {mustBeFloat}
    GroundTruth
  end

  methods
    % Constructor
    function obj = PlotterBox(x, lb, ub)
      obj.GroundTruth = x;
      obj.LowerBound = lb;
      obj.UpperBound = ub;
    end

    % Callback for optimization methods
    function obj = callback(obj,xk,fk,gk,t)
      x = obj.GroundTruth;
      obj.RecError(end+1) = norm(xk-x,1) / norm(x,1);
      obj.FuncValue(end+1) = fk;
      
      fp = (xk - gk) - xk;
      fp = min(obj.UpperBound, max(obj.LowerBound, fp));
      obj.ProjGradNorm(end+1) = norm(fp,1);
 
    end
  end
end