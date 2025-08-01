%  File:     GroupingRestrictor.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
classdef BoundRestrictor

  properties
    Index_pos
    Index_neg
    Size {mustBeInteger}
  end

  methods
    function obj = BoundRestrictor(P)
      obj.Size = size(P,2);
      obj.Index_pos = cell(obj.Size,1);
      obj.Index_neg = cell(obj.Size,1);
      
      for i=1:obj.Size
        obj.Index_pos{i} = find(P(:,i) > 0);
        obj.Index_neg{i} = find(P(:,i) < 0);
      end
    end

    % Assumes all entries of P are positive
    function [li,ui] = call(obj,xH,xh,lh,uh,Pnorm)
      assert( obj.Size == length(xH) );
    
      xl = zeros(obj.Size,1);
      xu = zeros(obj.Size,1);
      yl = lh - xh;
      yu = uh - xh;

      for i = 1:obj.Size
        idx_pos = obj.Index_pos{i};
        idx_neg = obj.Index_neg{i};

        if isempty(idx_neg)
          xl(i) = max(yl(idx_pos));
          xu(i) = min(yu(idx_pos));
        else
          % XXX: cost of negating yu/yl for every point?
          xl(i) = max(max(yl(idx_pos), -yu(idx_neg)));
          xu(i) = min(min(yu(idx_pos), -yl(idx_neg)));
        end
        % xl(i) = max(yl(idx_pos));
        % xu(i) = min(yu(idx_pos));
      end
      li = xH + xl./Pnorm;
      ui = xH + xu./Pnorm;
      
      % XXX: Conditions where d is non-empty?
      d = (ui - li) < 0;
      if ~isempty(d)
        tmp   = li(d);
        li(d) = ui(d);
        ui(d) = tmp;
      end
    end
  end
end
