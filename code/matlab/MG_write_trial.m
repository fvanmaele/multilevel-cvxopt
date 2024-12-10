function MG_write_trial(csv_name,out_mg,cb_mg,label)
  out_mg_c = cellfun(@(x) double(x),out_mg);
  
  Summarize(csv_name,cb_mg,out_mg_c(:,1),out_mg_c(:,3),out_mg_c(:,4),label)
end
