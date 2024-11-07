%  File:     huber_function.m
%  Author:   Jan Plier, University of Heidelberg
function [f,g] = huber_function(x,r)
%HUBER Summary of this function goes here
% x input value
% r smoothing parameter

f = zeros(size(x));
g = zeros(size(x));

f(abs(x) <= r) = (x(abs(x) <= r).^2)/(2*r);
f(abs(x) > r) = abs(x(abs(x) > r)) - r/2;

g(abs(x) <= r) = x(abs(x) <= r)/r;
g(abs(x) > r) = sign(x(abs(x) > r));

end

