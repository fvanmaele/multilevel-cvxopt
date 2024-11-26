library(cowplot)
library(ggpubr)

prow <- plot_grid(plot_constr_fvalue + theme(legend.position="none"),
          plot_unconstr_fvalue + theme(legend.position="none"), 
          plot_constr_fre + theme(legend.position="none"), 
          plot_unconstr_fre + theme(legend.position="none"), 
          #plot_constr_step + theme(legend.position="none"), 
          #plot_unconstr_step + theme(legend.position="none"), 
          ncol = 2)

legend <- ggpubr::get_legend(plot_constr_fvalue + theme(legend.position = "bottom"))

plot_grid(prow, legend, ncol = 1, rel_heights=c(1,.1))

          