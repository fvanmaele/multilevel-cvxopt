library(cowplot)
library(ggpubr)

# Plots -- legend below
prow1 <- plot_grid(plot_constr_fvalue + theme(legend.position="none"),
                   plot_constr_cpu + theme(legend.position="none"), ncol=2)
legend1 <- ggpubr::get_legend(plot_constr_fvalue + theme(legend.position = "bottom"))

prow2 <- plot_grid(plot_unconstr_fvalue + theme(legend.position="none"),
                   plot_unconstr_cpu + theme(legend.position = "none"), ncol=2)
legend2 <- ggpubr::get_legend(plot_unconstr_fvalue + theme(legend.position = "bottom"))

plot_grid(prow1, legend1, ncol = 1, rel_heights=c(1,.1))

plot_grid(prow2, legend2, ncol = 1, rel_heights=c(1,.1))

# Plots -- legend inside

plot_grid(plot_constr_fvalue, plot_constr_cpu, rel_heights)

plot_grid(plot_unconstr_fvalue, plot_unconstr_cpu)