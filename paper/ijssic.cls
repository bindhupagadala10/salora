\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{ijssic}[2025/02/19 International Journal on Smart \& Sustainable Intelligent Computing Class]

\LoadClass[twoside,a4paper,11pt]{article} % or one-side if needed

% Adjust header spacing
\setlength{\headheight}{60pt} % Increase if needed
\setlength{\headsep}{10pt}    % Increase the space between header and main text

% Required packages
\RequirePackage[top=1in, bottom=1in, left=0.625in, right=0.625in]{geometry} 
\RequirePackage{times}
\RequirePackage{graphicx}
\RequirePackage{amsmath, amssymb}
\RequirePackage{fancyhdr}
\RequirePackage{cite}
\RequirePackage{hyperref}
\RequirePackage{tcolorbox}

% Hyperlink setup
\hypersetup{
    colorlinks=true,
    urlcolor=blue,
    linkcolor=black,
    citecolor=black
}
\newcommand{\paperdoi}{} % Define DOI command

% Define a macro for the footer settings to be used in all pagestyles

\newcommand{\ijcmaleFooter}{
    \fancyfoot[L]{{\sffamily \fontsize{9}{11}\selectfont ISSN (Online): 3048-8508}}
    \fancyfoot[C]{{\sffamily \fontsize{9}{11}\selectfont \thepage}}
    \fancyfoot[R]{{\sffamily \fontsize{9}{11}\selectfont IJSSIC}}
    \renewcommand{\footrulewidth}{0.2pt} % Thin line above footer
}

% Header settings - first page 
\fancypagestyle{firstpage}{
    \fancyhead{} % Clear header
    \fancyfoot{} % Clear footer
    \fancyhead[R]{%
        {\sffamily \fontsize{10}{11}\selectfont % Set header font size to 9pt
        \begin{tabular}{r}
            International Journal on Smart \& Sustainable Intelligent Computing\\
            Vol. xx, Iss. xx, S. No. xxx, pp. xx--xx, Month Year\\
            ISSN (Online): 3048-8508
        \end{tabular}}
    }
    \ijcmaleFooter % Restore footer settings
}


\newcommand{\footerauthors}{} % Define an empty author command
% Header settings - Other pages 
\fancypagestyle{otherpages}{
    \fancyhead{} % Clear header
    \fancyfoot{} % Clear footer
    \fancyhead[LE]{\sffamily \footerauthors} % Even pages (left)
    \fancyhead[RO]{\sffamily \footerauthors} % Odd pages (right)
    \ijcmaleFooter % Restore footer settings
}

% Pre-title section with extra top space
\newcommand{\pretitlesection}{
    \begingroup % Local settings to avoid affecting rest of the document
    \setlength{\parskip}{0pt} % Remove extra paragraph spacing
    \setlength{\baselineskip}{10pt} % Reduce line spacing
    {\sffamily % Switch to sans-serif font
    \noindent Received: Date Month Year, Accepted: Date Month Year, Published: Date Month Year 

    \smallskip % Add minimal space before DOI (optional)

   \noindent DOI: \href{\paperdoi}{\paperdoi} % Use defined DOI
   }%

    \bigskip % Adjust space before the box

    \noindent
    \begin{tcolorbox}[width=0.5\textwidth, colframe=black, colback=gray!10, boxrule=0.5pt, left=1mm, right=1mm, top=1mm, bottom=1mm]
        \textbf{Research/Review Article}
    \end{tcolorbox}

    \endgroup % End local settings
}


% Title, author, and date definition
\renewcommand{\maketitle}{
    \thispagestyle{firstpage}
    \pretitlesection
    \begin{center}
        {\Large\textbf{\@title}\par}
        \vspace{0.5cm}
        {\@author}\par
        \vspace{0.5cm}
        {\@date}\par
    \end{center}
    \vspace{0.1cm}
    \pagestyle{otherpages} % Set the page style for subsequent pages
}

% Abstract definition
\renewenvironment{abstract}{
    \section*{Abstract}
    \small
}{
    \normalsize
    \vspace{0.5cm}
}

% Define Keywords section
\newcommand{\keywords}[1]{
    \noindent\textbf{Keywords:} #1
}

% Bibliography formatting
\renewcommand{\thebibliography}[1]{
    \section*{References}
    \small
    \list{[\arabic{enumi}]}{
        \usecounter{enumi}
        \leftmargin 0em
        \itemindent 0.5em
    }
}

% Figure formatting
\renewcommand{\thefigure}{\arabic{section}.\arabic{figure}}
\renewcommand{\figurename}{Figure}

% Table formatting
\renewcommand{\thetable}{\arabic{section}.\arabic{table}}
\renewcommand{\tablename}{Table}
\renewcommand{\arraystretch}{1.2}

\endinput
