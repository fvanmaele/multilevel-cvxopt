%  File:     Plotter.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
classdef Plotter
  %UNTITLED5 Summary of this class goes here
  %   Detailed explanation goes here

  properties
    RecError      % recovery error
    GradNorm      % norm of gradient
    FuncValue     % objective value
    GroundTruth
    CurrIterate   % current iterate
  end

  methods
    % Constructor
    function obj = Plotter(x)
      obj.GroundTruth = x;
    end

    % Callback for optimization methods
    function obj = callback(obj,xk,fk,gk)
      x = obj.GroundTruth;
      obj.RecError(end+1) = norm(xk-x,1) / norm(x,1);
      obj.GradNorm(end+1) = norm(gk,Inf);
      obj.FuncValue(end+1) = fk;
      obj.CurrIterate{end+1} = xk;
    end
  end
end