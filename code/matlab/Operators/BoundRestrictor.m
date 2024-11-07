%  File:     GroupingRestrictor.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
classdef BoundRestrictor

  properties
    Index
    Size {mustBeInteger}
  end

  methods
    function obj = BoundRestrictor(P)
      obj.Size = size(P,2);
      obj.Index = cell(obj.Size,1);
      
      for i=1:obj.Size
        obj.Index{i} = find(P(:,i));
      end
    end

    % Assumes all entries of P are positive
    function [li,ui] = call(obj,xh,yl,yu)
      assert( obj.Size == length(xh) );
    
      xl = zeros(obj.Size,1);
      xu = zeros(obj.Size,1);
      
      for i = 1:obj.Size
        idxs  = obj.Index{i};
        xl(i) = max(yl(idxs));
        xu(i) = min(yu(idxs));
      end
      li = xh + xl;
      ui = xh + xu;
      
      d = (ui - li) < 0;
      li(d) = ui(d);
    end
  end
end
