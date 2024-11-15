library(readr)
setwd("~/Seafile/Master/thesis-experiments")
data <- read_csv('results_gauss.csv', na = c("", "NA", "None"))

library(tidyr)
# lsq <- data %>% 
#     separate_wider_delim(cols=Problem, delim = '-', names = c('Problem', 'ID')) %>% 
#     group_by(ID) %>% filter(Problem == 'LSQ') %>% mutate(Problem = NULL)

bpdn1 <- data %>% 
    separate_wider_delim(cols=Problem, delim = '-', names = c('Problem', 'ID')) %>% 
    group_by(ID) %>% filter(Problem %in% c('BPDN1', 'LSQ_L1')) %>% mutate(Problem = NULL)

bpdn2 <- data %>% 
    separate_wider_delim(cols=Problem, delim = '-', names = c('Problem', 'ID')) %>% 
    group_by(ID) %>% filter(Problem %in% c('BPDN2', 'LSQ_L1')) %>% mutate(Problem = NULL)

bpdn3 <- data %>% 
    separate_wider_delim(cols=Problem, delim = '-', names = c('Problem', 'ID')) %>% 
    group_by(ID) %>% filter(Problem %in% c('BPDN3', 'LSQ_L1')) %>% mutate(Problem = NULL)

library(ggplot2)
methods <- c('ADMM', 'BFGS', 'L-BFGS', 'GDWolfe', 'HybridWolfe', 'NewtonWolfe')

# lsq %>% filter(Method %in% methods) %>% 
#     ggplot(aes(x=Method, y=x_forward_p)) + scale_y_log10() + 
#     geom_boxplot(fill='#A4A4A4') + ylab('FRE') + ggtitle('Least squares')

bpdn1 %>% filter(Method %in% methods) %>% 
    ggplot(aes(x=Method, y=x_forward_p)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('FRE') + ggtitle('Theta = 0.005') + theme_bw()

bpdn1 %>% filter(Method %in% methods) %>% 
    ggplot(aes(x=Method, y=process_time)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('Execution time') + ggtitle('Theta = 0.005') + theme_bw()

bpdn2 %>% filter(Method %in% methods) %>% 
    ggplot(aes(x=Method, y=x_forward_p)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('FRE') + ggtitle('Theta = 0.02') + theme_bw()

bpdn2 %>% filter(Method %in% methods) %>% 
    ggplot(aes(x=Method, y=process_time)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('Execution time') + ggtitle('Theta = 0.02') + theme_bw()

bpdn3 %>% filter(Method %in% methods) %>% 
    ggplot(aes(x=Method, y=x_forward_p)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('FRE') + ggtitle('Theta = 0.1') + theme_bw()

bpdn3 %>% filter(Method %in% methods) %>% 
    ggplot(aes(x=Method, y=process_time)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('Execution time') + ggtitle('Theta = 0.1') + theme_bw()
